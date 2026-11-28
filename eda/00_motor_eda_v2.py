"""Motor ID/EDA. El notebook incorpora este archivo: no requiere módulos externos locales."""
from pathlib import Path
import os, gc, json, csv, math, hashlib, time, warnings, shutil, functools, traceback, tempfile
import numpy as np
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats, signal, fft
from scipy.spatial.distance import jensenshannon
import matplotlib.pyplot as plt
import psutil
try:
    from IPython.display import display, HTML
except ImportError:
    display=print
    HTML=str

CFG = dict(seed=42, batch=131072, sample=25000, kde_sample=2048,
           windows=24, grid=[30,60,120,300,600,900,1800,3600,7200,14400,28800,86400],
           thresholds=[.5,.7,.8,.9,.99,.999], acf_lags=3600,
           bootstrap=100, calibration_fraction=.6, max_ram_gb=41,
           duckdb_gb=4, threads=2, mi_bins=12, mi_sample=20000,
           mi_lags=[1,5,10,30,60,90,300], show=True, timestamp_unit='ms')

def q(s): return "'" + str(s).replace("'", "''") + "'"
def ident(s): return '"' + str(s).replace('"','""') + '"'
def finite(x): return np.asarray(x, dtype=float)[np.isfinite(x)]
def constant(x):
    return len(x)<2 or np.ptp(x)<=32*np.finfo(float).eps*max(1.,float(np.max(np.abs(x))))
def safe_scale(x):
    x=finite(x)
    if not len(x): return 1.
    c=np.median(x)
    if c<=0: c=np.median(x[x>0]) if np.any(x>0) else 1.
    return float(c)

def signature_matches(actual, expected):
    """Drive puede cambiar mtime al sincronizar; la identidad usa tamaño y huella."""
    return (isinstance(actual,dict) and isinstance(expected,dict)
            and all(k in actual and k in expected and actual[k]==expected[k] for k in ('size','sha256')))

class EDA:
    def __init__(self, source, root, cfg=None):
        self.cfg=CFG | (cfg or {})
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True)
        self.cache=self.root/'datos'; self.cache.mkdir(exist_ok=True)
        self.source=Path(source); self.registry={}; self.status=[]
        self.checkpoints=self.root/(self.cfg.get('checkpoint_namespace','')+'checkpoints'); self.checkpoints.mkdir(exist_ok=True)
        self._tracking=[]
        with self.source.open('rb') as f:
            head=f.read(65536); f.seek(max(0,self.source.stat().st_size-65536)); tail=f.read(65536)
        signature=dict(version='checkpoint-v1',source=str(self.source.resolve()),
            size=self.source.stat().st_size,mtime_seconds=int(self.source.stat().st_mtime),edges=hashlib.sha256(head+tail).hexdigest(),
            config={k:v for k,v in self.cfg.items() if k!='show'})
        # Reutilizar la identidad previa si solamente cambió mtime en Drive.
        try:
            previous=json.loads((self.checkpoints/'ejecucion.json').read_text(encoding='utf-8'))
            identity=lambda d:{k:v for k,v in d.items() if k!='mtime_seconds'}
            if identity(previous)==identity(signature):signature=previous
        except (OSError,ValueError,TypeError):pass
        self.run_signature=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
        self._atomic_json(self.checkpoints/'ejecucion.json',signature)
        self.db=duckdb.connect()
        self.db.execute("SET TimeZone='UTC'")
        self.db.execute(f"SET memory_limit='{self.cfg['duckdb_gb']}GB'")
        self.db.execute(f"SET threads={self.cfg['threads']}")
        # Spill privado por conexión en disco LOCAL, nunca en el montaje FUSE de Drive.
        # Esta ruta efímera no forma parte de la firma de los checkpoints.
        scratch_parent=Path('/content') if Path('/content').is_dir() else Path(tempfile.gettempdir())
        self.temp_dir=Path(tempfile.mkdtemp(prefix='idyeda_duckdb_',dir=scratch_parent))
        free=shutil.disk_usage(self.temp_dir).free
        if free<2_000_000_000:
            self.db.close(); self.temp_dir.rmdir()
            raise OSError('Se necesitan al menos 2 GB libres en el disco local para los temporales de DuckDB.')
        self.db.execute(f"SET temp_directory={q(self.temp_dir)}")
        self.db.execute(f"SET max_temp_directory_size='{int((free-1_000_000_000)/1_000_000)}MB'")
        print('Temporales DuckDB (locales):',self.temp_dir,flush=True)
        print('Resultados y checkpoints (persistentes):',self.root,flush=True)
        self.db.execute('SET preserve_insertion_order=false')
        self.base=self.cache/'dataset_preparado.parquet'
        self.rng=np.random.default_rng(self.cfg['seed'])
        self.limit=min(self.cfg['max_ram_gb']*1e9, psutil.virtual_memory().total*.80)
        self.guard()

    def close(self):
        self.db.close()
        # DuckDB elimina sus archivos al cerrar; solo se retira el directorio si está vacío.
        try: self.temp_dir.rmdir()
        except OSError: pass

    @staticmethod
    def _atomic_json(path,value):
        temp=Path(str(path)+'.partial')
        with temp.open('w',encoding='utf-8') as f:
            json.dump(value,f,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))
            f.flush(); os.fsync(f.fileno())
        temp.replace(path)

    def _artifact(self,path):
        for tracked in self._tracking: tracked.add(str(Path(path).resolve()))

    @staticmethod
    def _file_signature(path):
        path=Path(path); stat=path.stat()
        if path.suffix=='.parquet':
            # El footer verifica cierre/esquema; un archivo .partial nunca pasa por aquí.
            pq.read_metadata(path)
            with path.open('rb') as f:
                head=f.read(4096); f.seek(max(0,stat.st_size-65536)); tail=f.read(65536)
            digest=hashlib.sha256(head+tail).hexdigest()
        else:
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
        return dict(size=stat.st_size,mtime_seconds=int(stat.st_mtime),sha256=digest)

    def _restore_base(self):
        self.sql(f'CREATE OR REPLACE VIEW base AS SELECT * FROM read_parquet({q(self.base)})')
        self.N=pq.read_metadata(self.base).num_rows
        self.cut=int(self.N*self.cfg['calibration_fraction'])

    def _progress(self,method,args,key,state):
        if method not in ['prepare','returns','volumes','trade_extra','taker','fourier','correlations']:
            return
        path=self.checkpoints/'progreso_variables.json'
        try: progress=json.loads(path.read_text(encoding='utf-8'))
        except (OSError,ValueError): progress={}
        progress[key]=dict(etapa=method,variable=str(args),estado=state,actualizado_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        self._atomic_json(path,progress)

    def checkpoint(self,method,args,kwargs):
        """Confirmar solo etapas terminadas y recuperar resultados/registro tras reiniciar el kernel."""
        def pack(v):
            if v is self: return {'__eda__':True}
            if isinstance(v,Path): return {'__path__':str(v)}
            if isinstance(v,tuple): return {'__tuple__':[pack(x) for x in v]}
            if isinstance(v,list): return [pack(x) for x in v]
            if isinstance(v,dict): return {k:pack(x) for k,x in v.items()}
            if isinstance(v,np.generic): return v.item()
            return v
        def unpack(v):
            if isinstance(v,list): return [unpack(x) for x in v]
            if isinstance(v,dict):
                if '__eda__' in v: return self
                if '__path__' in v: return Path(v['__path__'])
                if '__tuple__' in v: return tuple(unpack(x) for x in v['__tuple__'])
                return {k:unpack(x) for k,x in v.items()}
            return v
        token=json.dumps([self.run_signature,method.__name__,pack(args),pack(kwargs)],sort_keys=True)
        key=hashlib.sha256(token.encode()).hexdigest()
        marker=self.checkpoints/(method.__name__+'_'+key+'.json')
        cached=None
        if marker.exists():
            try:
                candidate=json.loads(marker.read_text(encoding='utf-8'))
                if candidate.get('complete') and all(signature_matches(self._file_signature(p),sig) for p,sig in candidate['artifacts'].items()): cached=candidate
            except (OSError,ValueError,pa.ArrowInvalid): pass
        if cached is not None:
            self.registry.update(cached['registry'])
            known={r['serie']:r for r in self.status}
            known.update({r['serie']:r for r in cached.get('status',[])})
            self.status=list(known.values())
            if method.__name__=='prepare': self._restore_base()
            for p in cached['artifacts']: self._artifact(p)
            print('CHECKPOINT recuperado:',method.__name__,str(args)[:100],flush=True)
            self._progress(method.__name__,args,key,'completo_recuperado')
            if self.cfg['show']:
                from IPython.display import FileLink
                for p in list(cached['artifacts'])[:12]: display(FileLink(p))
            return unpack(cached['result'])
        tracked=set(); self._tracking.append(tracked)
        self._progress(method.__name__,args,key,'en_curso_o_interrumpido_si_sesion_cerrada')
        before=dict(self.registry); previous_rng=self.rng
        self.rng=np.random.default_rng(int(key[:16],16))
        try:
            result=method(self,*args,**kwargs)
            delta={k:v for k,v in self.registry.items() if before.get(k)!=v or str(Path(v['path']).resolve()) in tracked}
            for r in delta.values(): self._artifact(r['path'])
            record=dict(complete=True,method=method.__name__,args=pack(args),result=pack(result),
                registry=delta,status=self.status,artifacts={p:self._file_signature(p) for p in tracked})
            self._atomic_json(marker,record)
            self._progress(method.__name__,args,key,'completo')
            print('CHECKPOINT guardado:',method.__name__,str(args)[:100],flush=True)
            return result
        except BaseException as exc:
            self._progress(method.__name__,args,key,'error_reanudable')
            self._atomic_json(self.checkpoints/'ultimo_error.json',dict(method=method.__name__,args=pack(args),
                error=repr(exc),traceback=traceback.format_exc(),complete=False))
            raise
        finally:
            self._tracking.pop(); self.rng=previous_rng

    def guard(self, reserve=512_000_000):
        rss=psutil.Process().memory_info().rss
        if rss+reserve>self.limit: raise MemoryError(f'RSS {rss/1e9:.2f} GB + reserva excede presupuesto {self.limit/1e9:.2f} GB')
        if psutil.virtual_memory().available<reserve: raise MemoryError('RAM disponible insuficiente')
        return rss

    def disk(self, needed):
        if shutil.disk_usage(self.root).free < needed+1_000_000_000:
            raise OSError(f'Se requieren al menos {(needed+1e9)/1e9:.1f} GB libres para esta etapa')

    def sql(self,s):
        self.guard(); return self.db.sql(s)

    def table(self, rows, folder, name):
        p=self.root/folder; p.mkdir(parents=True,exist_ok=True)
        rows=[dict(r) for r in rows]
        fields=list(dict.fromkeys(k for r in rows for k in r)) or ['estado']
        with (p/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
        if name not in ['estado_protocolos','registro_series','inventario_archivos']:
            self._artifact(p/(name+'.csv'))
        if self.cfg['show']:
            import html
            content='<tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in fields)+'</tr>'
            for r in rows[:80]: content+='<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in fields)+'</tr>'
            display(HTML(f'<b>{name}</b> ({len(rows)} filas; CSV completo)<div style="max-height:450px;overflow:auto"><table>{content}</table></div>'))
        return rows

    def fig(self, fig, folder, name):
        p=self.root/folder; p.mkdir(parents=True,exist_ok=True)
        fig.tight_layout(); fig.savefig(p/(name+'.png'),dpi=150,bbox_inches='tight')
        self._artifact(p/(name+'.png'))
        if self.cfg['show']: plt.show()
        plt.close(fig)

    def export(self,query,path):
        self.disk(100_000_000)
        tmp=Path(str(path)+'.partial')
        if tmp.exists(): tmp.unlink()  # Solo el parcial exacto de esta salida; no borrar resultados.
        self.sql(f"COPY ({query}) TO {q(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 65536)")
        tmp.replace(path)
        self._artifact(path)
        return path

    def prepare(self):
        schema=pq.read_schema(self.source)
        self.table([{'columna':f.name,'tipo':str(f.type)} for f in schema],'auditoria','columnas_originales')
        required=['close','volume_base','volume_quote','trade_count','taker_buy_base','taker_sell_base']
        if not set(required)<=set(schema.names): raise ValueError('Faltan columnas: '+str(set(required)-set(schema.names)))
        if 'close_timestamp_utc' not in schema.names: raise ValueError('Falta close_timestamp_utc; no se adivina la semántica temporal')
        t=schema.field('close_timestamp_utc').type
        temporal='try_cast(close_timestamp_utc AS TIMESTAMPTZ)'
        if pa.types.is_integer(t):
            # Contrato del generador: epoch UTC en milisegundos, cierre = apertura + 999 ms.
            # Conversión entera exacta: no pasar por segundos float ni adivinar por magnitud.
            unit=self.cfg['timestamp_unit']
            declared=(schema.metadata or {}).get(b'timestamp_unit',b'').decode()
            if unit!='ms' or (declared and declared!=unit):
                raise ValueError(f'Unidad temporal incompatible: configuración={unit!r}, metadata={declared!r}; este dataset requiere ms')
            invalid=self.sql(f'''SELECT count(*) FILTER(WHERE close_timestamp_utc IS NULL
                OR close_timestamp_utc<946684800000 OR close_timestamp_utc>=4102444800000)
                FROM read_parquet({q(self.source)})''').fetchall()[0][0]
            self.table([dict(columna='close_timestamp_utc',unidad=unit,zona='UTC',
                metodo='epoch_ms(BIGINT)',fuera_de_rango_o_nulos=invalid,
                rango_validado='2000-01-01 a 2100-01-01 exclusivo')],'auditoria','conversion_timestamp')
            if invalid:
                raise ValueError('Timestamps nulos o incompatibles con epoch ms entre 2000 y 2100; revisar auditoría, sin conversión automática de unidad')
            temporal='CAST(epoch_ms(CAST(close_timestamp_utc AS BIGINT)) AS TIMESTAMPTZ)'
        self.sql(f"CREATE OR REPLACE VIEW fuente AS SELECT *,{temporal} AS tiempo FROM read_parquet({q(self.source)})")
        bad=self.sql('SELECT count(*) FILTER(WHERE tiempo IS NULL),count(*)-count(DISTINCT tiempo) FROM fuente').fetchall()[0]
        self.table([dict(tiempos_invalidos=bad[0],duplicados=bad[1])],'auditoria','validacion_temporal')
        if any(bad): raise ValueError('Tiempos inválidos o duplicados: corregir explícitamente; no se eliminan en silencio')
        self.disk(self.source.stat().st_size*3)
        query='''WITH a AS (SELECT *,lag(tiempo) OVER(ORDER BY tiempo) anterior FROM fuente),
        b AS (SELECT *,CASE WHEN anterior IS NULL OR tiempo-anterior<>INTERVAL '1 second' THEN 1 ELSE 0 END corte FROM a)
        SELECT * EXCLUDE(anterior,corte),row_number() OVER(ORDER BY tiempo)-1 AS indice,
        sum(corte) OVER(ORDER BY tiempo)::BIGINT AS segmento,
        strftime(tiempo,'%d/%m/%Y %H:%M:%S:') || lpad((date_part('millisecond',tiempo)::BIGINT%1000)::VARCHAR,3,'0') AS fecha_utc
        FROM b ORDER BY tiempo'''
        self.result_unit('base_preparada',lambda:self.export(query,self.base))
        self.sql(f'CREATE OR REPLACE VIEW base AS SELECT * FROM read_parquet({q(self.base)})')
        gaps=self.sql("SELECT indice,fecha_utc,tiempo-lag(tiempo) OVER(ORDER BY indice) AS intervalo FROM base QUALIFY intervalo<>INTERVAL '1 second'").fetchall()
        self.table([{'indice':i,'fin_hueco_utc':t,'intervalo':str(d),'segundos_faltantes':max(0,d.total_seconds()-1)} for i,t,d in gaps],'auditoria','huecos_sin_imputacion')
        if any(d.total_seconds()%1 for _,_,d in gaps): raise ValueError('Rejilla irregular: no se interpreta una fila como un segundo')
        self.N=self.sql('SELECT count(*) FROM base').fetchall()[0][0]
        self.cut=int(self.N*self.cfg['calibration_fraction'])
        self.table([dict(filas=self.N,fin_calibracion_exclusivo=self.cut,embargo_segundos=300,
                         tratamiento_huecos='segmentar; no imputar',presupuesto_ram_gb=self.limit/1e9)],'auditoria','plan_temporal')
        for col in required:
            invalid=self.sql(f'SELECT count(*) FILTER(WHERE {ident(col)} IS NULL OR NOT isfinite({ident(col)}) OR {ident(col)}<0'+(' OR close=0' if col=='close' else '')+') FROM base').fetchall()[0][0]
            self.table([dict(columna=col,invalidos=invalid)],'auditoria','calidad_'+col)
            if invalid: raise ValueError(f'{col}: {invalid} valores inválidos. Requieren tratamiento explícito')
        checks=self.sql('''SELECT count(*) FILTER(WHERE trade_count<>floor(trade_count)) conteos_no_enteros,
        count(*) FILTER(WHERE taker_buy_base>volume_base+1e-10+1e-8*volume_base) compras_mayores_que_total,
        count(*) FILTER(WHERE volume_base=0 AND volume_quote<>0) volumen_quote_sin_base FROM base''').to_arrow_table().to_pylist()[0]
        self.table([checks],'auditoria','coherencia_economica')
        if any(checks.values()): raise ValueError('Incoherencias de conteo/volumen: revisar auditoría antes del EDA')
        return self

    def series(self,name,expression,folder,view='base',feature=True):
        path=self.cache/(name+'.parquet')
        self.export(f'SELECT indice,segmento,tiempo,CASE WHEN isfinite(valor) THEN valor END AS x FROM (SELECT indice,segmento,tiempo,cast(({expression}) AS DOUBLE) AS valor FROM {view}) ORDER BY indice',path)
        self.registry[name]=dict(path=str(path),folder=folder,feature=feature)
        return name

    def view(self,name): return f'read_parquet({q(self.registry[name]["path"])})'

    def sample(self,name,cal=False,lo=None,hi=None,cap=None):
        cap=cap or self.cfg['sample']; cond='isfinite(x)'
        if cal: cond+=f' AND indice<{self.cut-300 if name.startswith("objetivo_") else self.cut}'
        if lo is not None: cond+=f' AND indice>={lo}'
        if hi is not None: cond+=f' AND indice<{hi}'
        a=self.sql(f'SELECT x FROM {self.view(name)} WHERE {cond} ORDER BY hash(indice,{self.cfg["seed"]}) LIMIT {cap}').fetchnumpy()['x']
        return np.asarray(a,dtype=float)

    def values(self,name,lo,hi):
        a=self.sql(f'SELECT x FROM {self.view(name)} WHERE indice>={lo} AND indice<{hi} ORDER BY indice').fetchnumpy()['x']
        return np.ma.filled(a,np.nan).astype(float)

    def scale(self,name,returns=False):
        rows=[]; out=[]
        for scope,cond in [('historico','true'),('calibracion',f'indice<{self.cut}')]:
            med,mad,pos=self.sql(f'SELECT median(x),mad(x),median(x) FILTER(WHERE x>0) FROM {self.view(name)} WHERE isfinite(x) AND {cond}').fetchall()[0]
            c=1.4826*mad if returns else med
            fallback=not c or not np.isfinite(c) or c<=0
            if fallback: c=pos if pos and pos>0 else 1.
            out.append(float(c)); rows.append(dict(ambito=scope,c=c,fallback_mediana_positiva_o_unidad=fallback))
        self.table(rows,self.registry[name]['folder'],name+'_escala')
        return out

    def transform(self,name,kind,c,causal=True):
        folder=self.registry[name]['folder']; new=name+'_'+kind
        # Solo el tramo posterior a calibración se registra como feature utilizable.
        return self.series(new,f'{kind}(x/{c})',folder,self.view(name),feature=causal)

    def acf_full(self,name,mean,nlags):
        # FFT por bloques con solapamiento; resta los pares ya contados en la cola anterior.
        sums=np.zeros(nlags+1); counts=np.zeros(nlags+1); tail=np.array([]); last=None
        reader=self.sql(f'SELECT segmento,x FROM {self.view(name)} ORDER BY indice').arrow(self.cfg['batch'])
        def add(a,sign=1):
            valid=np.isfinite(a); y=np.where(valid,a-mean,0.)
            if not len(y): return
            k=min(nlags,len(y)-1); size=fft.next_fast_len(2*len(y)-1)
            fy=fft.rfft(y,size); fm=fft.rfft(valid.astype(float),size)
            sums[:k+1]+=sign*fft.irfft(fy*np.conj(fy),size)[:k+1]
            counts[:k+1]+=sign*np.rint(fft.irfft(fm*np.conj(fm),size)[:k+1])
        for b in reader:
            seg=b.column(0).to_numpy(); x=b.column(1).to_numpy(zero_copy_only=False)
            starts=np.r_[0,np.flatnonzero(np.diff(seg))+1,len(seg)]
            for a,z in zip(starts[:-1],starts[1:]):
                if last!=seg[a]: tail=np.array([])
                joined=np.r_[tail,x[a:z]]; add(joined); add(tail,-1)
                tail=joined[-nlags:]; last=seg[a]
            self.guard()
        cov=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
        return cov/cov[0] if cov[0]>0 else np.full_like(cov,np.nan),counts

    @staticmethod
    def pacf(r,maxlag=1000):
        out=np.full(maxlag+1,np.nan); out[0]=1.; phi=np.array([]); v=1.
        for k in range(1,min(len(r),maxlag+1)):
            if not np.isfinite(r[k]) or v<=1e-12: break
            a=(r[k]-np.dot(phi,r[1:k][::-1]))/v
            if abs(a)>=1: break
            phi=np.r_[phi-a*phi[::-1],a]; out[k]=a; v*=1-a*a
        return out

    def p1(self,name,count_mode=False):
        folder=self.registry[name]['folder']; v=self.view(name)
        cols='count(x) n,avg(x) media,median(x) mediana,var_samp(x) varianza,stddev_samp(x) sd,skewness(x) asimetria,kurtosis(x) curtosis_exceso,min(x) minimo,max(x) maximo,avg((x=0)::INT)*100 ceros_pct'
        r=self.result_unit(['P1_estadisticas',name,count_mode],lambda:self.sql(f'SELECT {cols} FROM {v} WHERE isfinite(x)').to_arrow_table().to_pylist()[0])
        s=self.sample(name)
        if not len(s): self.table([dict(estado='sin datos')],folder,name+'_P1'); return
        if count_mode: mode=self.sql(f'SELECT x FROM {v} GROUP BY x ORDER BY count(*) DESC,x LIMIT 1').fetchall()[0][0]
        else:
            width=(r['maximo']-r['minimo'])/512
            if width>0:
                bucket=self.sql(f'SELECT least(511,floor((x-({r["minimo"]}))/{width})) bin FROM {v} WHERE isfinite(x) GROUP BY bin ORDER BY count(*) DESC,bin LIMIT 1').fetchall()[0][0]
                mode=r['minimo']+(bucket+.5)*width
            else: mode=r['minimo']
        r.update(moda=mode,metodo_moda='frecuencia exacta' if count_mode else 'histograma 512 bins sobre todas las filas',
                 cv=r['sd']/abs(r['media']) if r['media'] and abs(r['media'])>1e-14 else None,
                 varianza_media_ratio=r['varianza']/r['media'] if r['media'] and r['media']>0 else None,
                 muestra_graficos=len(s))
        self.table([r],folder,name+'_P1_historico')
        fig,ax=plt.subplots(1,3,figsize=(17,4))
        plot=self.sql(f'SELECT indice,x FROM {v} WHERE indice%{max(1,self.N//10000)}=0 ORDER BY indice').fetchnumpy()
        ax[0].plot(plot['indice'],plot['x'],lw=.5); ax[0].set_title('Serie (diezmada solo para visualización)')
        hist_range=(float(s[0])-max(1e-10,abs(float(s[0]))*1e-8),float(s[0])+max(1e-10,abs(float(s[0]))*1e-8)) if constant(s) else None
        ax[1].hist(s,bins=100,range=hist_range,density=True,alpha=.5)
        if not constant(s):
            grid=np.linspace(s.min(),s.max(),512); ax[1].plot(grid,stats.gaussian_kde(s[:self.cfg['kde_sample']])(grid))
        ax[1].set_title('Histograma + KDE (muestra)'); ss=np.sort(s)
        ax[2].plot(ss,np.arange(1,len(ss)+1)/len(ss)); ax[2].set_title('FDA empírica (muestra)')
        fig.suptitle(name); self.fig(fig,folder,name+'_P1_serie_distribucion_FDA')
        ac,counts=self.acf_full(name,r['media'],max(1000,self.cfg['acf_lags'])); pc=self.pacf(ac)
        self.table([dict(rezago=i,ACF=a,pares=int(counts[i]),PACF=pc[i] if i<len(pc) else None) for i,a in enumerate(ac)],folder,name+'_P1_ACF_PACF')
        fig,ax=plt.subplots(figsize=(14,4)); ax.plot(ac); ax.set(xlabel='Rezago en segundos',title=name+' ACF histórica'); self.fig(fig,folder,name+'_P1_ACF_larga')
        for lag in [15,60,600,1000]:
            fig,ax=plt.subplots(figsize=(14,4)); ax.vlines(np.arange(1,lag+1),0,pc[1:lag+1]); ax.set(title=name+f' PACF Levinson-Durbin {lag}',xlabel='Rezago en segundos'); self.fig(fig,folder,name+f'_P1_PACF_{lag}')
        gc.collect()

    def windows(self,name,n,cal=False):
        end=self.cut if cal else self.N
        rows=self.sql(f'''SELECT (indice//{n})*{n} inicio FROM {self.view(name)} WHERE indice<{end}
            GROUP BY indice//{n} HAVING count(*)={n} AND count(x)={n} AND bool_and(isfinite(x)) AND min(segmento)=max(segmento)
            ORDER BY hash(inicio,{self.cfg['seed']}) LIMIT {self.cfg['windows']}''').fetchall()
        return [int(r[0]) for r in rows]

    def similarity(self,a,b):
        a=finite(a); b=finite(b)
        if not len(a) or not len(b): return dict(JS=np.nan,KS=np.nan,KDE=np.nan)
        edges=np.unique(np.quantile(b,np.linspace(0,1,65)))
        edges=np.r_[-np.inf,edges[1:-1],np.inf]
        p=np.histogram(a,edges)[0].astype(float); z=np.histogram(b,edges)[0].astype(float)
        js=1-float(jensenshannon(p/p.sum(),z/z.sum(),base=2))
        ks=1-float(stats.ks_2samp(a,b,method='asymp').statistic)
        if constant(a) or constant(b):
            overlap=float(constant(a) and constant(b) and np.isclose(a[0],b[0],rtol=1e-12,atol=1e-15))
        else:
            # KDE real, ancho Scott independiente; submuestreo reproducible acotado.
            aa=a[np.linspace(0,len(a)-1,min(len(a),self.cfg['kde_sample']),dtype=int)]
            bb=b[np.linspace(0,len(b)-1,min(len(b),self.cfg['kde_sample']),dtype=int)]
            ka,kb=stats.gaussian_kde(aa),stats.gaussian_kde(bb)
            pad=5*max(np.sqrt(ka.covariance[0,0]),np.sqrt(kb.covariance[0,0]))
            grid=np.linspace(min(a.min(),b.min())-pad,max(a.max(),b.max())+pad,1024)
            overlap=float(np.clip(np.trapezoid(np.minimum(ka(grid),kb(grid)),grid),0,1))
        return dict(JS=js,KS=ks,KDE=overlap)

    def p3(self,name,cal=False):
        folder=self.registry[name]['folder']; scope='calibracion' if cal else 'historico'
        ref=self.sample(name,cal=cal); detail=[]; summary=[]
        for n in self.cfg['grid']:
            for start in self.windows(name,n,cal):
                sims=self.similarity(self.values(name,start,start+n),ref)
                detail.append(dict(n=n,inicio=start,**sims))
            for metric in ['JS','KS','KDE']:
                vals=[d[metric] for d in detail if d['n']==n and np.isfinite(d[metric])]
                summary.append(dict(n=n,metrica=metric,ventanas=len(vals),mediana=float(np.median(vals)) if vals else np.nan,
                                    p10=float(np.quantile(vals,.1)) if vals else np.nan,p90=float(np.quantile(vals,.9)) if vals else np.nan))
        opts=[]
        for m in ['JS','KS','KDE']:
            for threshold in self.cfg['thresholds']:
                ns=[d['n'] for d in summary if d['metrica']==m and d['mediana']>=threshold]
                opts.append(dict(metrica=m,umbral=threshold,n_optimo=min(ns) if ns else None,estado='alcanzado' if ns else 'no alcanzado'))
        self.table(detail,folder,name+'_P3_'+scope+'_ventanas'); self.table(summary,folder,name+'_P3_'+scope+'_curvas')
        self.table(opts,folder,name+'_P3_'+scope+'_n_optimos')
        fig,axes=plt.subplots(1,3,figsize=(17,4))
        for ax,m in zip(axes,['JS','KS','KDE']):
            rows=[d for d in summary if d['metrica']==m]; ns=[d['n'] for d in rows]
            ax.plot(ns,[d['mediana'] for d in rows]); ax.fill_between(ns,[d['p10'] for d in rows],[d['p90'] for d in rows],alpha=.2)
            for t in self.cfg['thresholds']: ax.axhline(t,ls=':',lw=.5)
            ax.set(xscale='log',ylim=(0,1.01),title=m+' '+scope,xlabel='n segundos')
        self.fig(fig,folder,name+'_P3_'+scope+'_similitud')
        return sorted(set(r['n_optimo'] for r in opts if r['n_optimo'] is not None))

    def rolling(self,name,n,scope='calibracion'):
        folder=self.registry[name]['folder']; path=self.cache/f'{name}_P4_{scope}_n{n}.parquet'
        first=self.sql(f'SELECT x FROM {self.view(name)} WHERE isfinite(x) ORDER BY indice LIMIT 1').fetchall()
        center=first[0][0] if first else 0.
        self.disk(self.N*128)
        parts=self.checkpoints/('bloques_'+path.stem+'_'+self.run_signature[:16])
        parts.mkdir(exist_ok=True)
        files=[]
        for lo in range(0,self.N,self.cfg['batch']):
                hi=min(self.N,lo+self.cfg['batch'])
                part=parts/f'{lo:012d}_{hi:012d}.parquet'; receipt=part.with_suffix('.json')
                valid=False
                if receipt.exists() and part.exists():
                    try: valid=signature_matches(self._file_signature(part),json.loads(receipt.read_text())) and pq.read_metadata(part).num_rows==hi-lo
                    except (OSError,ValueError,pa.ArrowInvalid): pass
                if valid:
                    files.append(part); continue
                query=f'''WITH a AS (SELECT *,count(x) OVER w cantidad,avg(x) OVER w media,
                stddev_samp(x-({center})) OVER w sd,median(x) OVER w mediana,mad(x) OVER w mad,
                quantile_cont(x,.04) OVER w q04,quantile_cont(x,.96) OVER w q96
                FROM {self.view(name)} WHERE indice>={max(0,lo-n)} AND indice<{hi}
                WINDOW w AS(PARTITION BY segmento ORDER BY indice ROWS BETWEEN {n} PRECEDING AND 1 PRECEDING))
                SELECT indice,segmento,tiempo,x,media,sd,mediana,mad,q04,q96,
                CASE WHEN cantidad={n} THEN (x-media)/nullif(sd,0) END z_clasico,
                CASE WHEN cantidad={n} THEN (x-mediana)/nullif(1.4826*mad,0) END z_MAD,
                CASE WHEN cantidad={n} THEN (x-mediana)/nullif((q96-q04)/3.5014,0) END z_RIC92,
                cantidad={n} AS ventana_completa FROM a WHERE indice>={lo} ORDER BY indice'''
                tab=self.sql(query).to_arrow_table()
                partial=Path(str(part)+'.partial'); pq.write_table(tab,partial,compression='zstd')
                partial.replace(part); self._atomic_json(receipt,self._file_signature(part)); files.append(part)
                del tab; self.guard()
        writer=None
        try:
            for part in files:
                for batch in pq.ParquetFile(part).iter_batches(batch_size=self.cfg['batch']):
                    if writer is None: writer=pq.ParquetWriter(str(path)+'.partial',batch.schema,compression='zstd')
                    writer.write_batch(batch)
        finally:
            if writer: writer.close()
        Path(str(path)+'.partial').replace(path)
        self._artifact(path)
        row=self.sql(f'''SELECT var_samp(sd) varianza_sd,var_samp(media) varianza_media,
        var_samp(mediana) varianza_mediana,count(*) FILTER(WHERE ventana_completa AND mad=0) ventanas_MAD_cero,
        count(*) FILTER(WHERE ventana_completa AND q96=q04) ventanas_RIC_cero
        FROM read_parquet({q(path)}) WHERE ventana_completa''').to_arrow_table().to_pylist()
        self.table(row,folder,f'{name}_P1_rolling_{scope}_n{n}')
        for col in ['z_clasico','z_MAD','z_RIC92']:
            key=f'{name}_{col}_{scope}_n{n}'
            self.series(key,col,folder,f'read_parquet({q(path)})',feature=(scope=='calibracion'))
        return path

    def p5(self,name,ns=(),two=True):
        folder=self.registry[name]['folder']
        # Una única variable completa en disco mapeado; no se guarda la tabla multivariada en RAM.
        self.guard(reserve=self.N*80+512_000_000)
        mm_path=self.cache/(name+'_cola_temporal.dat')
        ref=np.memmap(mm_path,dtype='float64',mode='w+',shape=(self.N,))
        offset=0
        for b in self.sql(f'SELECT x FROM {self.view(name)} ORDER BY indice').arrow(self.cfg['batch']):
            a=b.column(0).to_numpy(zero_copy_only=False); ref[offset:offset+len(a)]=a; offset+=len(a)
        samples=[('historico_completo',ref)]
        segment_bounds=self.sql(f'SELECT min(indice),max(indice)+1 FROM {self.view(name)} GROUP BY segmento ORDER BY min(indice)').fetchall()
        for n in ns:
            for start in self.windows(name,n): samples.append((f'n{n}_inicio{start}',self.values(name,start,start+n)))
        parameters=[]; probabilities=[]
        for label,x in samples:
            for sign in ([1,-1] if two else [1]):
                temporal=sign*x; y=finite(temporal); tail='superior' if sign==1 else 'inferior'
                if len(y)<80:
                    parameters.append(dict(ambito=label,cola=tail,estado='muestra insuficiente (<80)')); continue
                quantiles=np.linspace(.8,.99,25); us=np.quantile(y,quantiles)
                excess=[np.mean(y[y>u]-u) if np.any(y>u) else np.nan for u in us]
                fig,ax=plt.subplots(figsize=(8,4)); ax.plot(us,excess,'o-'); ax.set(title=name+' '+label+' '+tail,xlabel='Umbral u',ylabel='Exceso medio')
                self.fig(fig,folder,f'{name}_P5_{label}_{tail}_exceso_medio')
                self.table([dict(u=u,exceso_medio=e,cuantil=c) for u,e,c in zip(us,excess,quantiles)],folder,f'{name}_P5_{label}_{tail}_exceso_medio')
                # Regla explícita: q95; se exporta sensibilidad q90/q95/q97.5. Sin elegir mirando objetivos.
                for quant in [.90,.95,.975]:
                    u=float(np.quantile(y,quant)); exc=y[y>u]-u
                    if len(exc)<30 or constant(exc):
                        parameters.append(dict(ambito=label,cola=tail,cuantil=quant,u=u,n_excesos=len(exc),estado='insuficiente o constante')); continue
                    xi,_,beta=stats.genpareto.fit(exc,floc=0)
                    boots=[]; block=max(2,int(round(len(y)**(1/3))))
                    bounds=segment_bounds if label=='historico_completo' else [(0,len(temporal))]
                    valid_starts=np.array([max(0,b-a-block+1) for a,b in bounds],dtype=np.int64)
                    cumulative=np.cumsum(valid_starts); origins=np.array([a for a,b in bounds],dtype=np.int64)
                    for _ in range(self.cfg['bootstrap']):
                        if cumulative[-1]==0: break
                        draws=self.rng.integers(0,cumulative[-1],math.ceil(len(temporal)/block))
                        groups=np.searchsorted(cumulative,draws,side='right')
                        starts=origins[groups]+draws-np.r_[0,cumulative[:-1]][groups]
                        yy=finite(temporal[starts[:,None]+np.arange(block)].ravel()[:len(temporal)])
                        ub=float(np.quantile(yy,quant)); ee=yy[yy>ub]-ub
                        if len(ee)<30 or constant(ee): continue
                        try:
                            xb,_,bb=stats.genpareto.fit(ee,floc=0)
                            if np.isfinite(xb) and bb>0: boots.append((xb,bb,ub))
                        except (ValueError,FloatingPointError): pass
                    ci=np.quantile(boots,[.025,.975],axis=0) if len(boots)>=20 else np.full((2,3),np.nan)
                    parameters.append(dict(ambito=label,cola=tail,cuantil=quant,u=u,xi=xi,beta=beta,
                        xi_inf=ci[0,0],xi_sup=ci[1,0],beta_inf=ci[0,1],beta_sup=ci[1,1],u_inf=ci[0,2],u_sup=ci[1,2],
                        n_excesos=len(exc),bootstrap_validos=len(boots),bloque_bootstrap=block,
                        estado='ajustado',interpretacion='probabilidad marginal; no pronostico'))
                    for mult in [0,.5,1,2,3,5,10]:
                        jump=mult*beta; prob=len(exc)/len(y)*stats.genpareto.sf(jump,xi,scale=beta)
                        probabilities.append(dict(ambito=label,cola=tail,cuantil=quant,y=jump,u=u,probabilidad=prob))
        self.table(parameters,folder,name+'_P5_GPD_parametros_IC95')
        self.table(probabilities,folder,name+'_P5_probabilidades_salto')
        del ref,samples,temporal,y; gc.collect()
        try: mm_path.unlink()
        except PermissionError: pass
        return parameters

    def p6(self,name):
        from arch import arch_model
        from statsmodels.stats.diagnostic import acorr_ljungbox,het_arch
        from statsmodels.tsa.stattools import adfuller
        folder=self.registry[name]['folder']; rows=[]
        blocks=self.sql(f"SELECT strftime(tiempo,'%Y-%m') mes,segmento,min(indice),max(indice)+1,count(*) FROM {self.view(name)} WHERE isfinite(x) GROUP BY mes,segmento ORDER BY mes,segmento").fetchall()
        for month,seg,lo,hi,count in blocks:
            if count<1000: rows.append(dict(mes=month,segmento=seg,estado='menos de 1000 observaciones')); continue
            x=self.values(name,lo,hi)
            if not np.isfinite(x).all(): rows.append(dict(mes=month,segmento=seg,estado='nulos internos: no comprimir tiempo')); continue
            scale=np.std(x)
            if constant(x):
                rows.append(dict(mes=month,segmento=seg,estado='serie constante a precisión numérica')); continue
            z=x/scale
            adf_p=adfuller(z[:min(len(z),20000)],maxlag=10,autolag='AIC')[1]
            if adf_p>.05:
                rows.append(dict(mes=month,segmento=seg,ADF_p=adf_p,estado='GARCH omitido: no se rechaza raíz unitaria al 5% en diagnóstico'))
                continue
            try:
                fit=arch_model(z,mean='Constant',vol='GARCH',p=1,q=1,dist='t',rescale=False).fit(disp='off',show_warning=False,options={'maxiter':500})
                p=fit.params; persistence=p['alpha[1]']+p['beta[1]']
                resid=np.asarray(fit.std_resid); resid=finite(resid)
                lb=acorr_ljungbox(resid,lags=[10,60],return_df=True)
                lb2=acorr_ljungbox(resid**2,lags=[10,60],return_df=True)
                rows.append(dict(mes=month,segmento=seg,n=len(x),mu=p['mu']*scale,omega=p['omega']*scale**2,
                    alpha=p['alpha[1]'],beta=p['beta[1]'],nu=p['nu'],persistencia=persistence,
                    half_life_segundos=np.log(.5)/np.log(persistence) if 0<persistence<1 else None,
                    Ljung_Box_60_p=lb['lb_pvalue'].iloc[-1],Ljung_Box_cuadrados_60_p=lb2['lb_pvalue'].iloc[-1],
                    ARCH_LM_p=het_arch(resid,nlags=10)[1],ADF_p=adf_p,convergencia=int(fit.convergence_flag),estado='ajustado'))
                fig,ax=plt.subplots(1,2,figsize=(12,4)); step=max(1,len(x)//10000)
                ax[0].plot(np.asarray(fit.conditional_volatility)[::step]*scale); ax[0].set_title('Volatilidad condicional retrospectiva')
                ax[1].hist(resid,bins=100,density=True); ax[1].set_title('Residuos estandarizados')
                self.fig(fig,folder,f'{name}_P6_{month}_segmento{seg}_GARCH_t')
                del fit,z,x,resid; gc.collect()
            except (ValueError,np.linalg.LinAlgError) as exc: rows.append(dict(mes=month,segmento=seg,estado=str(exc)))
        self.table(rows,folder,name+'_P6_GARCH_t_mensual')
        for key in ['alpha','beta','persistencia','nu','half_life_segundos']:
            vals=[r[key] for r in rows if r.get(key) is not None and r.get('convergencia')==0]
            if vals:
                fig,ax=plt.subplots(figsize=(7,4)); ax.hist(vals,bins=min(20,len(vals))); ax.set_title(name+' '+key+' entre meses/segmentos')
                self.fig(fig,folder,name+'_P6_distribucion_'+key)

    def ema(self,name,n):
        key=name+f'_EMA_n{n}'; path=self.cache/(key+'.parquet'); alpha=2/(n+1); state=None; last=None; writer=None
        reader=self.sql(f'SELECT indice,segmento,tiempo,x FROM {self.view(name)} ORDER BY indice').arrow(self.cfg['batch'])
        try:
            for b in reader:
                x=b.column(3).to_numpy(zero_copy_only=False); seg=b.column(1).to_numpy(); out=np.full(len(x),np.nan)
                cuts=np.r_[0,np.flatnonzero(np.diff(seg))+1,len(seg)]
                for a,z in zip(cuts[:-1],cuts[1:]):
                    if seg[a]!=last: state=None
                    xx=x[a:z]
                    # lfilter en tramos finitos para no propagar NaN permanentemente.
                    valid=np.isfinite(xx); bounds=np.r_[0,np.flatnonzero(np.diff(valid.astype(int)))+1,len(xx)]
                    for u,v in zip(bounds[:-1],bounds[1:]):
                        if not valid[u]: state=None; continue
                        if state is None:
                            state=xx[u]; out[a+u]=np.nan; u+=1
                        if u<v:
                            yy,_=signal.lfilter([alpha],[1,-(1-alpha)],xx[u:v],zi=[(1-alpha)*state])
                            out[a+u:a+v]=np.r_[state,yy[:-1]]; state=yy[-1]
                    last=seg[a]
                tab=pa.table({'indice':b.column(0),'segmento':b.column(1),'tiempo':b.column(2),'x':pa.array(out,mask=~np.isfinite(out))})
                if writer is None: writer=pq.ParquetWriter(str(path)+'.partial',tab.schema,compression='zstd')
                writer.write_table(tab)
        finally:
            if writer: writer.close()
        Path(str(path)+'.partial').replace(path)
        self._artifact(path)
        self.registry[key]=dict(path=str(path),folder=self.registry[name]['folder'],feature=True)
        return key

    def diff(self,name,new):
        return self.series(new,'x-lag(x) OVER(PARTITION BY segmento ORDER BY indice)',self.registry[name]['folder'],self.view(name))

    def join_series(self,names,expressions,new,folder,feature=True):
        frm=self.view(names[0])+' a'
        for j,name in enumerate(names[1:],1): frm+=f' JOIN {self.view(name)} s{j} USING(indice,segmento,tiempo)'
        return self.series(new,expressions,folder,frm,feature)

    def analyze(self,name,similarity=True,standardize=True,tails=None,garch=False,count=False):
        print('Analizando',name,flush=True); self.p1(name,count)
        ns=self.p3(name) if similarity else []
        calns=self.p3(name,True) if similarity else []
        if standardize:
            for scope,selected in [('historico',ns),('calibracion',calns)]:
                for n in selected: self.rolling(name,n,scope)
        if tails is not None: self.p5(name,ns,two=tails)
        if garch: self.p6(name)
        self.status.append(dict(serie=name,estado='terminada',n_historicos=ns,n_calibracion=calns))
        self.table(self.status,'auditoria','estado_protocolos')
        return ns,calns

    def volumes(self,col,prefix,restricted=False):
        raw=self.series(col,ident(col),col); histc,c=self.scale(raw)
        self.p1(raw,count_mode=(col=='trade_count'))
        trans=[]
        for kind in ['asinh','log1p']:
            # DuckDB usa ln(1+x); no depende de una función SQL log1p.
            expr=f'asinh(x/{c})' if kind=='asinh' else f'ln(1+x/{c})'
            new=self.series(col+'_'+kind,expr,col,self.view(raw)); trans.append(new)
            self.p1(new)
            desc=self.series(col+'_'+kind+'_historico',f'asinh(x/{histc})' if kind=='asinh' else f'ln(1+x/{histc})',col,self.view(raw),False)
            self.p1(desc)
        a=trans[0]; d=self.diff(a,'dl'+prefix)
        ns,calns=self.analyze(a,standardize=not restricted,tails=None if restricted else False)
        dns,dcalns=self.analyze(d,standardize=False,tails=None if restricted else True,garch=not restricted)
        if restricted: return
        self.p5(raw,sorted(set(ns+dns)),two=False)
        for scope,extra in [('historico',set(dns)-set(ns)),('calibracion',set(dcalns)-set(calns))]:
            for n in sorted(extra): self.rolling(a,n,scope)
        calns=sorted(set(calns+dcalns))
        if not calns:
            self.table([dict(estado='sin n óptimo de calibración; momentum e intensidad no definidos')],col,'estado_momentum'); return
        fast=min(calns); slow=max(calns)
        if fast==slow: slow=2*fast
        ef=self.ema(raw,fast); es=self.ema(raw,slow)
        mom=self.join_series([ef,es],'CASE WHEN a.x>0 AND s1.x>0 THEN ln(a.x/s1.x) END','mom_'+prefix,col)
        em=self.ema(a,fast); rp=self.rolling(a,fast,'calibracion')
        intensity=self.series('int_'+prefix,'asinh((a.x-e.x)/nullif(r.mad,0))',col,
            f'{self.view(a)} a JOIN {self.view(em)} e USING(indice,segmento,tiempo) JOIN read_parquet({q(rp)}) r USING(indice,segmento,tiempo)')
        self.p1(mom); self.p1(intensity)
        self.table([dict(n_rapida=fast,n_lenta=slow,alpha_rapida=2/(fast+1),alpha_lenta=2/(slow+1),regla_si_un_n='lenta=2*rápida')],col,'parametros_EMA')

    def redundancy_quote(self):
        if 'volume_base' not in self.registry: self.series('volume_base','volume_base','volume_base')
        a=self.sample('volume_base',cal=True); # escala congelada en calibración
        ca=safe_scale(a)
        cb=self.sql(f'SELECT median(volume_quote) FROM base WHERE indice<{self.cut}').fetchall()[0][0] or 1.
        tab=self.sql(f'SELECT asinh(volume_base/{ca}) a,asinh(volume_quote/{cb}) b FROM base WHERE indice<{self.cut} ORDER BY hash(indice,42) LIMIT {self.cfg["sample"]}').fetchnumpy()
        pear=stats.pearsonr(tab['a'],tab['b']).statistic; spear=stats.spearmanr(tab['a'],tab['b']).statistic
        mi=discrete_mi(tab['a'],tab['b'],bins=self.cfg['mi_bins'])
        identity=self.sql('SELECT avg(abs(volume_quote-volume_base*close)/nullif(volume_quote,0)) error_relativo_medio FROM base').fetchall()[0][0]
        self.table([dict(Pearson=pear,Spearman=spear,MI_nats=mi,aproximacion_vq_vb_close_error_relativo=identity,redundante=spear>.98,ambito='calibracion; muestra')],'volume_quote','redundancia')
        self.series('precio_medio_ejecutado','volume_quote/nullif(volume_base,0)','volume_quote')
        self.series('distancia_precio_medio_close','CASE WHEN volume_quote>0 AND volume_base>0 THEN ln(volume_quote/volume_base/close) END','volume_quote')
        self.series('barra_sin_volumen','(volume_base=0)::DOUBLE','volume_quote')
        for n in ['precio_medio_ejecutado','distancia_precio_medio_close','barra_sin_volumen']: self.p1(n)
        return spear>.98

    def trade_extra(self):
        name=self.series('tamano_medio_trade','volume_base/nullif(trade_count,0)','trade_count')
        self.series('barra_sin_trades','(trade_count=0)::DOUBLE','trade_count'); self.p1(name)
        _,c=self.scale(name)
        self.p1(self.series(name+'_asinh',f'asinh(x/{c})','trade_count',self.view(name)))

    def taker(self,col='taker_buy_base',identity=False):
        raw=self.series(col,ident(col),col); _,c=self.scale(raw)
        a=self.series(col+'_asinh',f'asinh(x/{c})',col,self.view(raw))
        l=self.series(col+'_log1p',f'ln(1+x/{c})',col,self.view(raw))
        self.p1(raw); self.p1(a); self.p1(l)
        if identity:
            params=self.p5(a,two=False)
            if 'taker_buy_base_asinh' in self.registry:
                buy=self.p5('taker_buy_base_asinh',two=False)
                self.table([dict(lado='compra',**r) for r in buy]+[dict(lado='venta',**r) for r in params],col,'comparacion_colas_compra_venta')
            return
        # n inicial del nivel para romper la dependencia circular EMA -> P3 -> EMA.
        pilot=self.p3(a,True); n=min(pilot) if pilot else 60
        self.table([dict(n_piloto=n,origen='P3 calibracion' if pilot else 'fallback explícito 60 s')],col,'EMA_piloto')
        suffix='' if col=='taker_buy_base' else '_venta_no_identidad'
        expr='CASE WHEN volume_base=0 THEN 0 ELSE 2*taker_buy_base/volume_base-1 END' if not suffix else 'CASE WHEN taker_buy_base+taker_sell_base=0 THEN 0 ELSE (taker_buy_base-taker_sell_base)/(taker_buy_base+taker_sell_base) END'
        imb=self.series('imb'+suffix,expr,col)
        if 'volume_base' not in self.registry: self.series('volume_base','volume_base','volume_base')
        if 'taker_buy_base' not in self.registry: self.series('taker_buy_base','taker_buy_base',col)
        if not suffix:
            eb=self.ema('taker_buy_base',n); ev=self.ema('volume_base',n)
            ims=self.join_series([eb,ev],'CASE WHEN s1.x=0 THEN 0 ELSE 2*a.x/s1.x-1 END','imb_s',col)
        else:
            eb=self.ema('taker_buy_base',n); es=self.ema(raw,n)
            ims=self.join_series([eb,es],'CASE WHEN a.x+s1.x=0 THEN 0 ELSE (a.x-s1.x)/(a.x+s1.x) END','imb_s'+suffix,col)
        d=self.diff(ims,'dimb'+suffix)
        self.p1(imb); ns,cn=self.analyze(ims,tails=True); dns,dcn=self.analyze(d,standardize=False,tails=True,garch=True)
        for scope,extra in [('historico',set(dns)-set(ns)),('calibracion',set(dcn)-set(cn))]:
            for n_extra in sorted(extra): self.rolling(ims,n_extra,scope)
        if cn:
            n=min(cn); em=self.ema(ims,n); rp=self.rolling(ims,n)
            ii=self.series('int_imb'+suffix,'asinh((a.x-e.x)/nullif(r.mad,0))',col,f'{self.view(ims)} a JOIN {self.view(em)} e USING(indice,segmento,tiempo) JOIN read_parquet({q(rp)}) r USING(indice,segmento,tiempo)')
            self.p1(ii)
        cv=self.sql(f'SELECT median(volume_base) FROM base WHERE indice<{self.cut}').fetchall()[0][0] or 1.
        v=self.sql(f'SELECT asinh(taker_buy_base/{c}) a,asinh(volume_base/{cv}) b FROM base WHERE indice<{self.cut} ORDER BY hash(indice,42) LIMIT {self.cfg["sample"]}').fetchnumpy()
        self.table([dict(Pearson=stats.pearsonr(v['a'],v['b']).statistic,Spearman=stats.spearmanr(v['a'],v['b']).statistic)],col,'correlacion_con_volumen')

    def sell_identity(self):
        r=self.sql('SELECT count(*) FILTER(WHERE abs(taker_sell_base-(volume_base-taker_buy_base))>1e-10+1e-8*abs(volume_base)) fallos,max(abs(taker_sell_base-(volume_base-taker_buy_base))) error_maximo FROM base').to_arrow_table().to_pylist()[0]
        self.table([r],'taker_sell_base','identidad_ventas_compras'); return r['fallos']==0

    def returns(self,h):
        name='r'+str(h)
        self.series(name,f'ln(close)-ln(lag(close,{h}) OVER(PARTITION BY segmento ORDER BY indice))','close')
        hc,c=self.scale(name,True)
        ns,cn=self.analyze(name,tails=True,garch=True)
        a=self.series(name+'_asinh',f'asinh(x/{c})','close',self.view(name)); an,acn=self.analyze(a,tails=True)
        historical=self.series(name+'_asinh_historico',f'asinh(x/{hc})','close',self.view(name),False)
        self.p1(historical); self.p3(historical)
        self.universal(name,sorted(set(ns+an)))
        return name

    def targets(self):
        for h in [5,10,30,60,90,300]:
            self.series(f'objetivo_r_mas_{h}',f'ln(lead(close,{h}) OVER(PARTITION BY segmento ORDER BY indice))-ln(close)','close',feature=False)

    def final_dataset(self):
        present=[h for h in [1,5,10,60,90] if 'r'+str(h) in self.registry]
        if not present: return
        query='SELECT b.*,'+','.join(f'r{h}.x AS r{h}' for h in present)+' FROM base b'
        for h in present: query+=f' LEFT JOIN {self.view("r"+str(h))} r{h} USING(indice)'
        query+=' ORDER BY b.indice'
        self.disk(self.source.stat().st_size*2+self.N*8*len(present))
        self.export(query,self.root/'dataset_final_con_retornos.parquet')
        self.table([dict(archivo='dataset_final_con_retornos.parquet',retornos=present,objetivos='separados; no incluidos como features')],'auditoria','dataset_final')

    def universal(self,name,ns):
        # Post-hoc explícito: signo del retorno neto de la ventana, sin sumar retornos h solapados.
        folder='close'; bands=[]; summaries=[]; comparisons=[]
        for n in ns:
            groups={('positivo',s):[] for s in ['MAD','RIC92']}; groups.update({('negativo',s):[] for s in ['MAD','RIC92']})
            means={'positivo':[],'negativo':[]}; starts_by_group={'positivo':[],'negativo':[]}
            for start in self.windows(name,n):
                if start==0: continue
                netrows=self.sql(f'SELECT ln(max(close) FILTER(WHERE indice={start+n-1}))-ln(max(close) FILTER(WHERE indice={start-1})) FROM base WHERE indice IN ({start-1},{start+n-1}) HAVING min(segmento)=max(segmento)').fetchall()
                net=netrows[0] if netrows else None
                if not net or net[0] is None or net[0]==0: continue
                group='positivo' if net[0]>0 else 'negativo'; x=finite(self.values(name,start,start+n)); means[group].append(float(x.mean()))
                starts_by_group[group].append(start)
                # Z causal precalculado con historia hasta t-1; clasificación grupal sigue siendo retrospectiva.
                path=self.cache/f'{name}_P4_historico_n{n}.parquet'
                if not path.exists(): self.rolling(name,n,'historico')
                z=self.sql(f'SELECT z_MAD,z_RIC92 FROM read_parquet({q(path)}) WHERE indice>={start} AND indice<{start+n}').fetchnumpy()
                for scale,col in [('MAD','z_MAD'),('RIC92','z_RIC92')]: groups[group,scale].append(finite(z[col]))
            fig,axes=plt.subplots(1,2,figsize=(12,4))
            for (group,scale),arrays in groups.items():
                z=np.concatenate(arrays) if arrays else np.array([])
                for level in [.90,.95,.99]:
                    bounds=np.quantile(z,[(1-level)/2,1-(1-level)/2]) if len(z) else [np.nan,np.nan]
                    bands.append(dict(n=n,grupo=group,escala=scale,cobertura=level,inferior=bounds[0],superior=bounds[1],observaciones=len(z),interpretacion='banda central empírica post-hoc; no IC ni señal causal'))
                if len(z): axes[0 if scale=='MAD' else 1].hist(z,bins=100,density=True,histtype='step',label=group)
            for ax,scale in zip(axes,['MAD','RIC92']): ax.set_title(scale); ax.legend()
            self.fig(fig,folder,f'{name}_universal_n{n}')
            for group,x in means.items():
                x=np.asarray(x)
                summaries.append(dict(n=n,grupo=group,ventanas=len(x),media=float(x.mean()) if len(x) else None,sd=float(x.std(ddof=1)) if len(x)>1 else None,
                    mediana=float(np.median(x)) if len(x) else None,asimetria=float(stats.skew(x)) if len(x)>2 else None,curtosis=float(stats.kurtosis(x)) if len(x)>3 else None))
            # Comparar distribuciones de medias de ventana con su referencia de la misma unidad.
            p=np.array(means['positivo']); neg=np.array(means['negativo']); hist=np.r_[p,neg]
            for label,aa,bb in [('positivo_vs_negativo',p,neg),('positivo_vs_historico',p,hist),('negativo_vs_historico',neg,hist)]:
                comparisons.append(dict(n=n,comparacion=label,distancia_Wasserstein=stats.wasserstein_distance(aa,bb) if len(aa) and len(bb) else np.nan,**self.similarity(aa,bb)))
            pooled={}
            for group,starts in starts_by_group.items():
                if not starts: continue
                intervals=pa.table({'inicio':starts,'fin':[s+n for s in starts]}); self.db.register('ventanas_grupo',intervals)
                view=f'(SELECT v.indice,w.inicio AS segmento,v.tiempo,v.x FROM {self.view(name)} v JOIN ventanas_grupo w ON v.indice>=w.inicio AND v.indice<w.fin)'
                key=self.series(f'{name}_grupo_{group}_n{n}','x','close',view,False)
                self.p1(key); self.p3(key); pooled[group]=self.sample(key)
            for group,a in pooled.items():
                comparisons.append(dict(n=n,comparacion=group+'_distribucion_media_vs_historico',**self.similarity(a,self.sample(name))))
            if len(pooled)==2:
                comparisons.append(dict(n=n,comparacion='distribuciones_medias_positivo_vs_negativo',**self.similarity(pooled['positivo'],pooled['negativo'])))
        self.table(bands,folder,name+'_bandas_universales_90_95_99'); self.table(summaries,folder,name+'_grupos_medias_estadisticas'); self.table(comparisons,folder,name+'_grupos_similitud')

    def correlations(self):
        names=[n for n,r in self.registry.items() if r['feature'] or n.startswith('objetivo_')]
        # Índices comunes, sin comprimir el tiempo ni desplazar una muestra aleatoria.
        selected=self.sql(f'SELECT indice,segmento FROM base WHERE indice>={self.cut+300} AND indice<{self.N-300} ORDER BY hash(indice,42) LIMIT {self.cfg["mi_sample"]}').to_arrow_table()
        if selected.num_rows<100: raise ValueError('Menos de 100 filas posteriores a calibración y embargo')
        self.db.register('indices_correlacion',selected)
        arrays={}; edges={}
        for name in names:
            vals=self.sql(f'SELECT v.x FROM indices_correlacion i LEFT JOIN {self.view(name)} v USING(indice,segmento) ORDER BY i.indice').fetchnumpy()['x']
            arrays[name]=np.ma.filled(vals,np.nan).astype(float)
            train=self.sample(name,cal=True,cap=self.cfg['mi_sample'])
            edges[name]=np.unique(np.quantile(train,np.linspace(0,1,self.cfg['mi_bins']+1)))[1:-1] if len(train) else np.array([])
        if 'r1' not in self.registry: self.series('r1','ln(close)-ln(lag(close) OVER(PARTITION BY segmento ORDER BY indice))','close')
        z=self.sql(f'SELECT v.x FROM indices_correlacion i LEFT JOIN {self.view("r1")} v ON v.indice=i.indice-1 AND v.segmento=i.segmento ORDER BY i.indice').fetchnumpy()['x']
        z=np.ma.filled(z,np.nan).astype(float); train=self.sample('r1',True)
        ze=np.unique(np.quantile(train,np.linspace(0,1,self.cfg['mi_bins']+1)))[1:-1]
        results={m:np.full((len(names),len(names)),np.nan) for m in ['Pearson','Spearman','MI','CMI_dado_r1_t_menos_1']}
        counts=np.zeros((len(names),len(names)),dtype=int)
        for i,a in enumerate(names):
            for j in range(i,len(names)):
                b=names[j]; x,y=arrays[a],arrays[b]; mask=np.isfinite(x)&np.isfinite(y); counts[i,j]=counts[j,i]=mask.sum()
                if mask.sum()<100: continue
                xx,yy=x[mask],y[mask]
                values=[stats.pearsonr(xx,yy).statistic if np.std(xx)*np.std(yy)>0 else np.nan,
                    stats.spearmanr(xx,yy).statistic if np.std(xx)*np.std(yy)>0 else np.nan,
                    discrete_mi(x,y,bins=self.cfg['mi_bins'],edges=[edges[a],edges[b]]),
                    discrete_mi(x,y,z,bins=self.cfg['mi_bins'],edges=[edges[a],edges[b],ze])]
                for mat,value in zip(results.values(),values): mat[i,j]=mat[j,i]=value
        def matrix_report(mat,labels,columns,title):
            self.table([dict(variable=label,**dict(zip(columns,row))) for label,row in zip(labels,mat)],'close/correlogramas',title)
            # Páginas legibles: exportación completa en CSV y mosaicos PNG sin omitir variables.
            for a in range(0,len(labels),24):
                for b in range(0,len(columns),24):
                    sub=mat[a:a+24,b:b+24]; fig,ax=plt.subplots(figsize=(13,11))
                    im=ax.imshow(sub,aspect='auto',cmap='coolwarm' if title in ['Pearson','Spearman'] else 'viridis',
                        vmin=-1 if title in ['Pearson','Spearman'] else 0,vmax=1 if title in ['Pearson','Spearman'] else None)
                    ax.set_xticks(range(sub.shape[1]),columns[b:b+24],rotation=90,fontsize=6)
                    ax.set_yticks(range(sub.shape[0]),labels[a:a+24],fontsize=6); ax.set_title(title+' | evaluación posterior a calibración'); fig.colorbar(im,ax=ax)
                    self.fig(fig,'close/correlogramas',f'{title}_filas{a}_columnas{b}')
        for title,mat in results.items(): matrix_report(mat,names,names,title)
        self.table([dict(variable=n,**dict(zip(names,row))) for n,row in zip(names,counts)],'close/correlogramas','observaciones_por_par')
        destinations=names  # Features y objetivos como destinos; jamás objetivos como predictores.
        features=[n for n in names if self.registry[n]['feature']]
        lagrows=[]
        for lag in self.cfg['mi_lags']:
            mat=np.full((len(features),len(destinations)),np.nan)
            for i,name in enumerate(features):
                xx=self.sql(f'SELECT v.x FROM indices_correlacion i LEFT JOIN {self.view(name)} v ON v.indice=i.indice-{lag} AND v.segmento=i.segmento ORDER BY i.indice').fetchnumpy()['x']
                xx=np.ma.filled(xx,np.nan).astype(float)
                for j,target in enumerate(destinations):
                    yy=arrays[target]; value=discrete_mi(xx,yy,edges=[edges[name],edges[target]])
                    mat[i,j]=value; lagrows.append(dict(feature=name,destino=target,rezago_segundos=lag,MI_nats=value,n=int(np.sum(np.isfinite(xx)&np.isfinite(yy)))))
            matrix_report(mat,features,destinations,f'MI_rezago_{lag}s')
        self.table(lagrows,'close/correlogramas','MI_con_rezagos')
        self.table([dict(estimador='histograma cuantiles de calibración',bins=self.cfg['mi_bins'],unidades='nats',condicion_CMI='r1(t-1)',
            advertencia='estimación discretizada sesgada en muestra finita; asociación no causalidad; no p-valores',muestra=selected.num_rows)],'close/correlogramas','metodologia_MI_CMI')
        del arrays; gc.collect()

    def fourier(self,h):
        # Increments disjuntos de h segundos; los r_h rolling solapados no son incrementos de un precio muestreado a h.
        rows=[]
        days=self.sql("SELECT date_trunc('day',tiempo) dia,min(indice),max(indice)+1,min(segmento),max(segmento) FROM base GROUP BY dia ORDER BY dia").fetchall()
        for day,lo,hi,s0,s1 in days:
            if s0!=s1 or hi-lo<3600:
                rows.append(dict(dia=str(day),h=h,estado='omitido: hueco o bloque menor a 1 hora')); continue
            # Requiere cierre anterior y bloque regular. El corte del día no se usa como salto artificial.
            tab=self.sql(f'SELECT indice,close FROM base WHERE indice>={lo} AND indice<{hi} AND (indice-{lo})%{h}=0 ORDER BY indice').fetchnumpy()
            inc=np.diff(np.log(tab['close'])); n=len(inc)
            if n<128:
                rows.append(dict(dia=str(day),h=h,n=n,estado='omitido: menos de 128 incrementos')); continue
            result=fourier_parameters(inc)
            N,M=result['N'],result['M']; coeff=fourier_coefficients(inc,N,M)
            grid=np.linspace(.02,.98,256)
            ks=np.arange(-M,M+1); spot=np.real(np.exp(2j*np.pi*np.outer(grid,ks)) @ ((1-np.abs(ks)/(M+1))*coeff))
            # T=1 en optimización; conversión a varianza por segundo al presentar.
            duration=n*h; spot=spot/duration
            row=dict(dia=str(day),h=h,n=n,duracion_segundos=duration,disponible_desde_indice=hi-1,
                     fraccion_spot_negativa=float(np.mean(spot<0)),**result)
            rows.append(row)
            fig,ax=plt.subplots(figsize=(12,4)); ax.plot(grid*duration,spot); ax.set(title=f'Fourier r{h} {day}: N={N}, M={M} (retrospectivo)',xlabel='Segundos dentro del bloque',ylabel='Varianza por segundo')
            self.fig(fig,'close/fourier',f'r{h}_Fourier_{str(day)[:10]}_N{N}_M{M}')
            self.table([dict(segundo=t*duration,varianza_por_segundo=v,disponible_desde_indice=hi-1) for t,v in zip(grid,spot)],'close/fourier',f'r{h}_Fourier_{str(day)[:10]}_trayectoria')
        self.table(rows,'close/fourier',f'r{h}_Fourier_parametros_Mancino2022')


def fourier_coefficients(increments,N,M):
    """Ecuación (2) con T=1: c_k(v)=sum c_j(dp)c_(k-j)(dp)/(2N+1)."""
    n=len(increments)
    if N+M>=n/2: raise ValueError('N+M debe estar bajo Nyquist para evitar aliasing')
    f=fft.fft(increments); j=np.arange(-N,N+1)
    return np.array([np.sum(f[j%n]*f[(k-j)%n])/(2*N+1) for k in range(-M,M+1)])


def fourier_parameters(increments):
    """c-AMISE ec.13 T=1; IVV Fourier-Fejér de Curato/Mancino/Sanfelici (2015), ec.5."""
    from scipy.optimize import minimize_scalar
    x=np.asarray(increments); n=len(x)
    N0=max(2,int(.5*np.sqrt(n))); M0=max(1,int(.1*n**.25))
    Nmax=min(int(10*np.sqrt(n)),n//2-int(2*n**.25)-2); Mmax=max(M0,int(2*n**.25))
    Npilot=min(n//4,max(N0,int(2*np.sqrt(n))))
    Mpilot=max(2,int(n**.125))
    cp=fourier_coefficients(x,Npilot,Mpilot); ks=np.arange(-Mpilot,Mpilot+1)
    iv=max(float(cp[Mpilot].real),1e-30)
    iq=max(float(np.sum(np.abs(cp)**2)),iv**2)
    # Fórmula (5) de 2015, reescalada a T=1. Sin corrección adicional de ruido.
    ivv=max(float(np.sum((1-np.abs(ks)/Mpilot)*(2*np.pi*ks)**2*np.abs(cp)**2)/(Mpilot+1)),1e-30)
    noise=max(float(np.mean(x*x)/2),1e-30) # Bandi-Russell, límite de alta frecuencia; contiene señal finita.
    def objective(N,M): return 2*iq*M/(3*N)+ivv/(3*M)+noise*iv*M*N/(9*n)+noise**2*N**3*M/(15*n*n)
    # Dado N, Ψ=A(N)M+B/M es convexo en M: perfil analítico y búsqueda escalar acotada.
    def best_m(N):
        A=2*iq/(3*N)+noise*iv*N/(9*n)+noise**2*N**3/(15*n*n)
        return float(np.clip(np.sqrt(ivv/(3*A)),M0,min(Mmax,N-1)))
    opt=minimize_scalar(lambda N:objective(N,best_m(N)),bounds=(N0,Nmax),method='bounded')
    candidates=[]
    for N in set([N0,Nmax,int(np.floor(opt.x)),int(np.ceil(opt.x))]):
        for M in set([M0,int(np.floor(best_m(N))),int(np.ceil(best_m(N)))]):
            if 0<M<N and N+M<n/2: candidates.append((objective(N,M),N,M))
    value,N,M=min(candidates)
    sensitivity=[]
    for factor in [.5,2.]:
        def om(N):
            A=2*iq/(3*N)+noise*iv*N/(9*n)+noise**2*N**3/(15*n*n)
            return float(np.clip(np.sqrt(factor*ivv/(3*A)),M0,min(Mmax,N-1)))
        def of(N):
            mm=om(N)
            return objective(N,mm)+(factor-1)*ivv/(3*mm)
        rr=minimize_scalar(of,bounds=(N0,Nmax),method='bounded')
        sensitivity.append(dict(factor_IVV=factor,N=int(round(rr.x)),M=int(round(om(rr.x)))))
    return dict(N=N,M=M,IV_piloto=iv,IQ_piloto=iq,IVV_piloto=ivv,ruido_piloto=noise,c_AMISE=value,
                N_min=N0,N_max=Nmax,M_min=M0,M_max=Mmax,c=N/np.sqrt(n),a=M/np.sqrt(N),
                N_piloto=Npilot,M_piloto=Mpilot,sensibilidad_IVV=json.dumps(sensitivity),
                metodo='ec.13 perfil analítico; IVV Fourier-Fejer 2015 ec.5; pilotos finitos',
                estado='descriptivo; no feature intra-bloque')


def discrete_mi(x,y,z=None,bins=12,edges=None):
    """MI/CMI de variables discretizadas, en nats. CMI=I(X;Y|Z), no correlación parcial."""
    arrays=[np.asarray(x),np.asarray(y)]+([] if z is None else [np.asarray(z)])
    mask=np.logical_and.reduce([np.isfinite(a) for a in arrays]); arrays=[a[mask] for a in arrays]
    if len(arrays[0])<20: return np.nan
    if edges is None: edges=[np.unique(np.quantile(a,np.linspace(0,1,bins+1)))[1:-1] for a in arrays]
    ds=[np.searchsorted(e,a,side='right') for a,e in zip(arrays,edges)]
    def entropy(seq):
        _,counts=np.unique(np.stack(seq,axis=1),axis=0,return_counts=True); p=counts/counts.sum(); return -np.dot(p,np.log(p))
    if z is None: return max(0.,entropy(ds[:1])+entropy(ds[1:2])-entropy(ds))
    return max(0.,entropy([ds[0],ds[2]])+entropy([ds[1],ds[2]])-entropy([ds[2]])-entropy(ds))


def checkpointed(method):
    @functools.wraps(method)
    def wrapped(self,*args,**kwargs):
        return self.checkpoint(method,args,kwargs)
    return wrapped

for _stage in ['prepare','series','scale','p1','p3','rolling','p5','p6','ema','analyze',
               'volumes','redundancy_quote','trade_extra','taker','sell_identity','returns',
               'targets','final_dataset','universal','correlations','fourier']:
    setattr(EDA,_stage,checkpointed(getattr(EDA,_stage)))

# Extensión del motor: ejecución modular y checkpoints por resultado.
ENGINE_VERSION = 'modular-2.0'
VARIABLES = ['close','volume_base','volume_quote','trade_count','taker_buy_base','taker_sell_base']

def encode_result(v):
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,Path): return str(v)
    raise TypeError(type(v).__name__)

class ModularEDA(EDA):
    def __init__(self,source,root,cfg=None,family=None):
        super().__init__(source,root,CFG | (cfg or {}) | {'engine_version':ENGINE_VERSION})
        self.family=family
        self.shared_names=set()
        self._unit_index={}; self._hash_cache={}
        # Fragmentos append-only: no truncar ni reutilizar un archivo de una sesión cortada.
        self.journals=self.checkpoints/'resultados_confirmados';self.journals.mkdir(exist_ok=True)
        for path in sorted(self.journals.glob('*.jsonl')):
            with path.open(encoding='utf-8') as f:
                for line in f:
                    try:
                        record=json.loads(line); payload=record['payload']
                        if hashlib.sha256(payload.encode()).hexdigest()!=record['sha256']:continue
                        event=json.loads(payload);self._unit_index[event['key']]=event
                    except (ValueError,KeyError):continue
        import uuid
        self.journal=self.journals/(uuid.uuid4().hex+'.jsonl')

    def _file_signature(self,path):
        p=Path(path);s=p.stat();key=(str(p.resolve()),s.st_size,s.st_mtime_ns)
        if key not in self._hash_cache:self._hash_cache[key]=EDA._file_signature(p)
        return self._hash_cache[key]

    def result_unit(self,label,fn):
        key=hashlib.sha256(json.dumps([self.run_signature,label],sort_keys=True,default=encode_result).encode()).hexdigest()
        old=self._unit_index.get(key)
        if old:
            try:
                if all(signature_matches(self._file_signature(p),s) for p,s in old['artifacts'].items()):
                    for p in old['artifacts']:self._artifact(p)
                    return old['result']
            except (OSError,ValueError,pa.ArrowInvalid):pass
        self.guard(); tracked=set();self._tracking.append(tracked);previous=self.rng
        self.rng=np.random.default_rng(int(key[:16],16))
        try:
            value=fn()
            event=dict(key=key,label=label,result=value,artifacts={p:self._file_signature(p) for p in tracked})
            payload=json.dumps(event,ensure_ascii=False,default=encode_result)
            record=json.dumps(dict(payload=payload,sha256=hashlib.sha256(payload.encode()).hexdigest()),ensure_ascii=False)
            with self.journal.open('a',encoding='utf-8') as f:
                f.write(record+'\n');f.flush();os.fsync(f.fileno())
            event=json.loads(payload);self._unit_index[key]=event
            return event['result']
        finally:self._tracking.pop();self.rng=previous

    def table(self,rows,folder,name):
        # No anidar de nuevo la carpeta de la variable dentro de su raíz independiente.
        if self.family and folder==self.family:folder=''
        elif self.family and folder.startswith(self.family+'/'):folder=folder[len(self.family)+1:]
        if not self.family and self.cfg.get('checkpoint_namespace')=='00_':
            folder='';name=name if name.startswith('00_') else '00_'+name
        return super().table(rows,folder,name)

    def fig(self,fig,folder,name):
        if self.family and folder==self.family:folder=''
        elif self.family and folder.startswith(self.family+'/'):folder=folder[len(self.family)+1:]
        return super().fig(fig,folder,name)

    def acf_full(self,name,mean,nlags):
        result=self.result_unit(['P1_ACF',name,mean,nlags],lambda: [a.tolist() for a in super(ModularEDA,self).acf_full(name,mean,nlags)])
        return np.asarray(result[0]),np.asarray(result[1])

    def similarity(self,a,b):
        return super().similarity(a,b)

    def series(self,name,expression,folder,view='base',feature=True):
        if name in self.shared_names:return name
        return super().series(name,expression,folder,view,feature)

    def publish_registry(self,extra=None):
        selected={n:r for n,r in self.registry.items() if r['folder']==self.family}
        doc=dict(version=ENGINE_VERSION,family=self.family,shared_signature=self.shared_signature,
                 root=str(self.root),registry=selected,complete=False)
        doc.update(extra or {})
        self._atomic_json(self.root/'registro_variable.json',doc)
        return doc

    def p3(self,name,cal=False):
        folder=self.registry[name]['folder'];scope='calibracion' if cal else 'historico'
        ref=self.sample(name,cal=cal);detail=[];summary=[]
        for n in self.cfg['grid']:
            for start in self.windows(name,n,cal):
                def work():
                    row=dict(n=n,inicio=start,**self.similarity(self.values(name,start,start+n),ref))
                    self.table([row],folder,f'{name}_P3_{scope}_n{n}_inicio{start}')
                    return row
                detail.append(self.result_unit(['P3',name,cal,n,start],work))
            for metric in ['JS','KS','KDE']:
                vals=[d[metric] for d in detail if d['n']==n and np.isfinite(d[metric])]
                summary.append(dict(n=n,metrica=metric,ventanas=len(vals),mediana=float(np.median(vals)) if vals else np.nan,
                    p10=float(np.quantile(vals,.1)) if vals else np.nan,p90=float(np.quantile(vals,.9)) if vals else np.nan))
        opts=[]
        for metric in ['JS','KS','KDE']:
            for threshold in self.cfg['thresholds']:
                ns=[r['n'] for r in summary if r['metrica']==metric and r['mediana']>=threshold]
                opts.append(dict(metrica=metric,umbral=threshold,n_optimo=min(ns) if ns else None,estado='alcanzado' if ns else 'no alcanzado'))
        self.table(detail,folder,name+'_P3_'+scope+'_ventanas');self.table(summary,folder,name+'_P3_'+scope+'_curvas')
        self.table(opts,folder,name+'_P3_'+scope+'_n_optimos')
        fig,axes=plt.subplots(1,3,figsize=(17,4))
        for ax,m in zip(axes,['JS','KS','KDE']):
            rows=[r for r in summary if r['metrica']==m];ns=[r['n'] for r in rows]
            ax.plot(ns,[r['mediana'] for r in rows]);ax.fill_between(ns,[r['p10'] for r in rows],[r['p90'] for r in rows],alpha=.2)
            for t in self.cfg['thresholds']:ax.axhline(t,ls=':',lw=.5)
            ax.set(xscale='log',ylim=(0,1.01),title=m+' '+scope,xlabel='n segundos')
        self.fig(fig,folder,name+'_P3_'+scope+'_similitud')
        return sorted({r['n_optimo'] for r in opts if r['n_optimo'] is not None})

    def p5(self,name,ns=(),two=True):
        folder=self.registry[name]['folder'];parameters=[];probabilities=[]
        windows=[('historico_completo',0,self.N)]
        windows += [(f'n{n}_inicio{s}',s,s+n) for n in ns for s in self.windows(name,n)]
        for label,lo,hi in windows:
            context={}
            def data(sign):
                if context.get('sign')!=sign:
                    context.clear();self.guard(reserve=(hi-lo)*32+512_000_000)
                    context['x']=sign*self.values(name,lo,hi);context['y']=finite(context['x']);context['sign']=sign
                return context['x'],context['y']
            bounds=self.sql(f'SELECT min(indice)-{lo},max(indice)+1-{lo} FROM {self.view(name)} WHERE indice>={lo} AND indice<{hi} GROUP BY segmento').fetchall()
            for sign in ([1,-1] if two else [1]):
                tail='superior' if sign==1 else 'inferior'
                def mean_excess():
                    _,y=data(sign)
                    if len(y)<80:return {'estado':'menos de 80 observaciones'}
                    qs=np.linspace(.8,.99,25);us=np.quantile(y,qs)
                    rows=[dict(u=float(u),cuantil=float(c),exceso_medio=float(np.mean(y[y>u]-u)) if np.any(y>u) else np.nan) for u,c in zip(us,qs)]
                    self.table(rows,folder,f'{name}_P5_{label}_{tail}_exceso_medio')
                    fig,ax=plt.subplots(figsize=(8,4));ax.plot(us,[r['exceso_medio'] for r in rows],'o-');ax.set(title=name+' '+label+' '+tail,xlabel='u',ylabel='Exceso medio')
                    self.fig(fig,folder,f'{name}_P5_{label}_{tail}_exceso_medio');return {'estado':'completo'}
                self.result_unit(['P5_exceso',name,label,sign],mean_excess)
                for quant in [.9,.95,.975]:
                    def fit_and_ci():
                        temporal,y=data(sign)
                        if len(y)<80:return dict(param=dict(ambito=label,cola=tail,cuantil=quant,estado='muestra insuficiente'),prob=[])
                        u=float(np.quantile(y,quant));exc=y[y>u]-u
                        if len(exc)<30 or constant(exc):return dict(param=dict(ambito=label,cola=tail,cuantil=quant,u=u,n_excesos=len(exc),estado='insuficiente o constante'),prob=[])
                        fitted=self.result_unit(['P5_MLE',name,label,sign,quant],lambda:list(stats.genpareto.fit(exc,floc=0)))
                        xi,_,beta=fitted;del exc
                        block=max(2,int(round(len(y)**(1/3))));valid=np.array([max(0,b-a-block+1) for a,b in bounds]);cumulative=np.cumsum(valid);origins=np.array([a for a,b in bounds])
                        boots=[]
                        for replicate in range(self.cfg['bootstrap']):
                            def boot():
                                if not len(cumulative) or cumulative[-1]==0:return None
                                # Índices por lotes, no una matriz N×bloque. Buffer en disco LOCAL.
                                fn=self.temp_dir/'bootstrap.dat';buf=np.memmap(fn,dtype='float64',mode='w+',shape=(len(temporal),))
                                pos=0
                                while pos<len(temporal):
                                    num=min(max(1,self.cfg['batch']//block),math.ceil((len(temporal)-pos)/block))
                                    draws=self.rng.integers(0,cumulative[-1],num);groups=np.searchsorted(cumulative,draws,side='right')
                                    starts=origins[groups]+draws-np.r_[0,cumulative[:-1]][groups]
                                    sampled=temporal[starts[:,None]+np.arange(block)].ravel();take=min(len(sampled),len(temporal)-pos)
                                    buf[pos:pos+take]=sampled[:take];pos+=take
                                ub=float(np.nanquantile(buf,quant));ee=np.asarray(buf[buf>ub])-ub
                                del buf
                                try:fn.unlink()
                                except PermissionError:pass
                                if len(ee)<30 or constant(ee):return None
                                try:
                                    xb,_,bb=stats.genpareto.fit(ee,floc=0)
                                    return [float(xb),float(bb),ub] if np.isfinite(xb) and bb>0 else None
                                except (ValueError,FloatingPointError):return None
                            estimate=self.result_unit(['P5_bootstrap',name,label,sign,quant,replicate],boot)
                            if estimate is not None:boots.append(estimate)
                        ci=np.quantile(boots,[.025,.975],axis=0) if len(boots)>=20 else np.full((2,3),np.nan)
                        count=int(np.sum(y>u));row=dict(ambito=label,cola=tail,cuantil=quant,u=u,xi=xi,beta=beta,
                            xi_inf=ci[0,0],xi_sup=ci[1,0],beta_inf=ci[0,1],beta_sup=ci[1,1],u_inf=ci[0,2],u_sup=ci[1,2],n_excesos=count,
                            bootstrap_validos=len(boots),bloque_bootstrap=block,estado='ajustado',interpretacion='probabilidad marginal; no pronostico')
                        probs=[dict(ambito=label,cola=tail,cuantil=quant,u=u,y=m*beta,probabilidad=count/len(y)*stats.genpareto.sf(m*beta,xi,scale=beta)) for m in [0,.5,1,2,3,5,10]]
                        prefix=f'{name}_P5_{label}_{tail}_q{quant}'
                        self.table([row],folder,prefix+'_parametros');self.table(probs,folder,prefix+'_saltos')
                        return dict(param=row,prob=probs)
                    result=self.result_unit(['P5_ajuste',name,label,sign,quant],fit_and_ci)
                    parameters.append(result['param']);probabilities.extend(result['prob'])
            context.clear();gc.collect()
        self.table(parameters,folder,name+'_P5_GPD_parametros_IC95');self.table(probabilities,folder,name+'_P5_probabilidades_salto')
        return parameters

    def p6(self,name):
        from arch import arch_model
        from statsmodels.stats.diagnostic import acorr_ljungbox,het_arch
        from statsmodels.tsa.stattools import adfuller
        folder=self.registry[name]['folder'];rows=[]
        blocks=self.sql(f"SELECT strftime(tiempo,'%Y-%m') mes,segmento,min(indice),max(indice)+1,count(*) FROM {self.view(name)} WHERE isfinite(x) GROUP BY mes,segmento ORDER BY mes,segmento").fetchall()
        for month,seg,lo,hi,count in blocks:
            def work():
                row=dict(mes=month,segmento=seg,n=count)
                if count<1000:row['estado']='menos de 1000 observaciones';return row
                x=self.values(name,lo,hi)
                if not np.isfinite(x).all() or constant(x):row['estado']='nulos internos o constante';return row
                scale=np.std(x);z=x/scale;adf=adfuller(z[:20000],maxlag=10,autolag='AIC')[1];row['ADF_p']=adf
                if adf>.05:row['estado']='no se rechaza raíz unitaria';return row
                fit=arch_model(z,mean='Constant',vol='GARCH',p=1,q=1,dist='t',rescale=False).fit(disp='off',show_warning=False,options={'maxiter':500})
                pp=fit.params;rho=pp['alpha[1]']+pp['beta[1]'];resid=finite(np.asarray(fit.std_resid))
                row.update(mu=pp['mu']*scale,omega=pp['omega']*scale**2,alpha=pp['alpha[1]'],beta=pp['beta[1]'],nu=pp['nu'],persistencia=rho,
                    half_life_segundos=np.log(.5)/np.log(rho) if 0<rho<1 else None,
                    Ljung_Box_60_p=acorr_ljungbox(resid,lags=[60],return_df=True)['lb_pvalue'].iloc[-1],
                    Ljung_Box_cuadrados_60_p=acorr_ljungbox(resid**2,lags=[60],return_df=True)['lb_pvalue'].iloc[-1],
                    ARCH_LM_p=het_arch(resid,nlags=10)[1],convergencia=int(fit.convergence_flag),estado='ajustado')
                fig,axes=plt.subplots(1,2,figsize=(12,4));axes[0].plot(np.asarray(fit.conditional_volatility)[::max(1,len(x)//10000)]*scale)
                axes[0].set_title('Volatilidad condicional retrospectiva');axes[1].hist(resid,bins=100,density=True);axes[1].set_title('Residuos estandarizados')
                self.fig(fig,folder,f'{name}_P6_{month}_segmento{seg}_GARCH_t')
                self.table([row],folder,f'{name}_P6_{month}_segmento{seg}_parametros');return row
            row=self.result_unit(['P6',name,month,seg,lo,hi],work);rows.append(row)
            self.table([row],folder,f'{name}_P6_{month}_segmento{seg}_estado')
        self.table(rows,folder,name+'_P6_GARCH_t_mensual')
        for key in ['alpha','beta','persistencia','nu','half_life_segundos']:
            vals=[r[key] for r in rows if r.get(key) is not None and r.get('convergencia')==0]
            if vals:
                fig,ax=plt.subplots(figsize=(7,4));ax.hist(vals,bins=min(20,len(vals)));ax.set_title(name+' '+key+' entre bloques');self.fig(fig,folder,name+'_P6_distribucion_'+key)

    def fourier(self,h):
        # Increments disjuntos de h segundos; los r_h rolling solapados no son incrementos de un precio muestreado a h.
        rows=[]
        days=self.sql("SELECT CAST(date_trunc('day',tiempo) AS DATE) dia,min(indice),max(indice)+1,min(segmento),max(segmento) FROM base GROUP BY dia ORDER BY dia").fetchall()
        for day,lo,hi,s0,s1 in days:
            def work():
                if s0!=s1 or hi-lo<3600:
                    return dict(dia=str(day),h=h,estado='omitido: hueco o bloque menor a 1 hora')
                # Requiere cierre anterior y bloque regular. El corte del día no se usa como salto artificial.
                tab=self.sql(f'SELECT indice,CAST(close AS DOUBLE) AS "close" FROM base WHERE indice>={lo} AND indice<{hi} AND (indice-{lo})%{h}=0 ORDER BY indice').fetchnumpy()
                inc=np.diff(np.log(tab['close'])); n=len(inc)
                if n<128:
                    return dict(dia=str(day),h=h,n=n,estado='omitido: menos de 128 incrementos')
                result=fourier_parameters(inc)
                N,M=result['N'],result['M']; coeff=fourier_coefficients(inc,N,M)
                grid=np.linspace(.02,.98,256)
                ks=np.arange(-M,M+1); spot=np.real(np.exp(2j*np.pi*np.outer(grid,ks)) @ ((1-np.abs(ks)/(M+1))*coeff))
                # T=1 en optimización; conversión a varianza por segundo al presentar.
                duration=n*h; spot=spot/duration
                row=dict(dia=str(day),h=h,n=n,duracion_segundos=duration,disponible_desde_indice=hi-1,
                         fraccion_spot_negativa=float(np.mean(spot<0)),**result)
                fig,ax=plt.subplots(figsize=(12,4)); ax.plot(grid*duration,spot); ax.set(title=f'Fourier r{h} {day}: N={N}, M={M} (retrospectivo)',xlabel='Segundos dentro del bloque',ylabel='Varianza por segundo')
                self.fig(fig,'close/fourier',f'r{h}_Fourier_{str(day)[:10]}_N{N}_M{M}')
                self.table([dict(segundo=t*duration,varianza_por_segundo=v,disponible_desde_indice=hi-1) for t,v in zip(grid,spot)],'close/fourier',f'r{h}_Fourier_{str(day)[:10]}_trayectoria')
                return row
            rows.append(self.result_unit(['Fourier',h,str(day),lo,hi],work))
        self.table(rows,'close/fourier',f'r{h}_Fourier_parametros_Mancino2022')

def save_shared(eda):
    root=eda.root
    for h in [1,5,10,60,90]:
        eda.series('r'+str(h),f'ln(close)-ln(lag(close,{h}) OVER(PARTITION BY segmento ORDER BY indice))','close')
    eda.targets();eda.final_dataset()
    indices=root/'00_indices_dependencias.parquet'
    def samples():
        query=f"""(SELECT indice,segmento,'cal' AS split FROM base WHERE indice<{eda.cut-300}
                    ORDER BY hash(indice,42) LIMIT {eda.cfg['mi_sample']}) UNION ALL
                  (SELECT indice,segmento,'eval' AS split FROM base WHERE indice>={eda.cut+300} AND indice<{eda.N-300}
                    ORDER BY hash(indice,42) LIMIT {eda.cfg['mi_sample']})"""
        eda.export(query,indices)
        targets=[n for n in eda.registry if n.startswith('objetivo_')]
        query='SELECT i.*,'+','.join(f't{k}.x AS {ident(n)}' for k,n in enumerate(targets))+',z.x AS condicion FROM read_parquet('+q(indices)+') i'
        for k,n in enumerate(targets):query+=f' LEFT JOIN {eda.view(n)} t{k} USING(indice,segmento)'
        query+=f' LEFT JOIN {eda.view("r1")} z ON z.indice=i.indice-1 AND z.segmento=i.segmento ORDER BY i.indice'
        eda.export(query,root/'00_muestras_objetivos.parquet')
    eda.result_unit('preparacion_muestras',samples)
    paths=[eda.base,indices,root/'00_muestras_objetivos.parquet']+[Path(r['path']) for r in eda.registry.values()]
    doc=dict(version=ENGINE_VERSION,signature=eda.run_signature,cfg=eda.cfg,N=eda.N,cut=eda.cut,
             base=str(eda.base),indices=str(indices),target_sample=str(root/'00_muestras_objetivos.parquet'),
             registry=eda.registry,artifacts={str(p):eda._file_signature(p) for p in paths},complete=True)
    eda._atomic_json(root/'00_preparacion_manifest.json',doc)
    eda.table([dict(estado='preparación completa',filas=eda.N,variables=VARIABLES)],'','00_estado_preparacion')
    return doc


def read_shared(root):
    meta=json.loads((Path(root)/'00_preparacion_manifest.json').read_text(encoding='utf-8'))
    if not meta.get('complete') or meta['version']!=ENGINE_VERSION:raise ValueError('Ejecutar primero 01_Preparacion_general')
    return meta


def load_variable(root,family):
    root=Path(root);meta=read_shared(root)
    if family not in VARIABLES:raise ValueError(family)
    for path,signature in meta['artifacts'].items():
        actual=EDA._file_signature(path)
        if not signature_matches(actual,signature):
            raise ValueError(f'Preparación modificada/incompleta: {path}. Tamaño esperado/actual: {signature.get("size")}/{actual.get("size")}; huella esperada/actual: {signature.get("sha256")}/{actual.get("sha256")}. La fecha de modificación no interviene; no se sobrescribió ningún dato.')
    cfg=meta['cfg'].copy();cfg.pop('checkpoint_namespace',None)
    cfg['shared_signature']=meta['signature']
    eda=ModularEDA(meta['base'],root/('02_'+family),cfg,family)
    eda.base=Path(meta['base']);eda._restore_base()
    eda.shared_signature=meta['signature'];eda.shared_meta=meta
    eda.registry={n:dict(r,feature=(family=='close' and not n.startswith('objetivo_'))) for n,r in meta['registry'].items()}
    eda.shared_names=set(eda.registry)
    eda.publish_registry()
    return eda


def save_feature_samples(eda):
    own={n:r for n,r in eda.registry.items() if r['feature'] and r['folder']==eda.family}
    names=sorted(own);meta=eda.shared_meta;samples={}
    for lag in [0]+eda.cfg['mi_lags']:
        path=eda.root/f'muestras_features_lag{lag}.parquet'
        def work():
            table=eda.sql(f'SELECT * FROM read_parquet({q(meta["indices"])}) ORDER BY indice').to_arrow_table()
            eda.guard(reserve=table.num_rows*max(1,len(names))*24+512_000_000)
            eda.db.register('indices_exportacion',table)
            for name in names:
                vals=eda.sql(f'SELECT v.x FROM indices_exportacion i LEFT JOIN {eda.view(name)} v ON v.indice=i.indice-{lag} AND v.segmento=i.segmento ORDER BY i.indice').fetchnumpy()['x']
                vals=np.ma.filled(vals,np.nan).astype(float)
                table=table.append_column(name,pa.array(vals,mask=~np.isfinite(vals)))
            tmp=Path(str(path)+'.partial');pq.write_table(table,tmp,compression='zstd');tmp.replace(path);eda._artifact(path)
        eda.result_unit(['muestras_features',names,lag],work);samples[str(lag)]=str(path)
    return dict(family=eda.family,features=names,samples=samples,shared_signature=eda.shared_signature,
                sample_signatures={p:eda._file_signature(p) for p in samples.values()})


def dependency_report(eda,shared,collections,prefix,targets_only=False):
    target=pq.read_table(shared['target_sample']);ids=target['indice'].to_numpy();split=target['split'].to_pylist()
    train=np.array([s=='cal' for s in split]);test=~train
    if test.sum()<100:raise ValueError('Menos de 100 observaciones de evaluación tras embargo')
    arrays={};features=[];edge={};z=target['condicion'].to_numpy()
    def edges(x):
        a=x[train & np.isfinite(x)]
        return np.unique(np.quantile(a,np.linspace(0,1,eda.cfg['mi_bins']+1)))[1:-1] if len(a) else np.array([])
    ze=edges(z)
    def load(c,lag):
        if c['shared_signature']!=shared['signature']:raise ValueError('Variables de preparaciones diferentes')
        p=c['samples'][str(lag)]
        if not signature_matches(eda._file_signature(p),c['sample_signatures'][p]):raise ValueError('Muestra modificada/incompleta: '+p)
        table=pq.read_table(p)
        if not np.array_equal(ids,table['indice'].to_numpy()) or split!=table['split'].to_pylist():raise ValueError('Índices de muestras incompatibles')
        return table
    total=sum(len(c['features']) for c in collections)
    eda.guard(reserve=len(ids)*(total+12)*24+512_000_000)
    for c in collections:
        table=load(c,0)
        for n in c['features']:
            key=c['family']+'::'+n;arrays[key]=table[n].to_numpy();features.append(key)
    targets=[n for n in target.column_names if n.startswith('objetivo_')]
    for n in targets:arrays[n]=target[n].to_numpy()
    for n,x in arrays.items():edge[n]=edges(x)
    destinations=targets if targets_only else list(arrays)
    rows=features if targets_only else list(arrays)
    metrics=['Pearson','Spearman','MI','CMI_dado_r1_t_menos_1','n','n_CMI']
    def pair(a,b,x,lag=0):
        # The canonical key is shared by the target-only and family reports.
        ka,kb=(a,b) if lag else tuple(sorted([a,b]))
        def work():
            xx=x[test];yy=arrays[b][test];zz=z[test];mask=np.isfinite(xx)&np.isfinite(yy)
            n=int(mask.sum());nc=int(np.sum(mask & np.isfinite(zz)))
            vals=[np.nan]*4
            if n>=100:
                vals=[float(stats.pearsonr(xx[mask],yy[mask]).statistic) if not constant(xx[mask]) and not constant(yy[mask]) else np.nan,
                      float(stats.spearmanr(xx[mask],yy[mask]).statistic) if not constant(xx[mask]) and not constant(yy[mask]) else np.nan,
                      discrete_mi(xx,yy,edges=[edge[a],edge[b]]),
                      discrete_mi(xx,yy,zz,edges=[edge[a],edge[b],ze]) if nc>=100 else np.nan]
            result=dict(zip(metrics,vals+[n,nc]))
            path=eda.root/'dependencias_pares_progreso.csv';exists=path.exists()
            with path.open('a',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=['origen','destino','lag']+metrics)
                if not exists:writer.writeheader()
                writer.writerow(dict(origen=a,destino=b,lag=lag,**result));f.flush();os.fsync(f.fileno())
            return result
        return eda.result_unit(['dependencia_par',shared['signature'],ka,kb,lag],work)
    def report(mat,rr,cc,title):
        eda.table([dict(variable=n,**dict(zip(cc,row))) for n,row in zip(rr,mat)],'',prefix+'_'+title)
        if title in ['n','n_CMI'] or title.startswith('n_LMI'):return
        for i in range(0,len(rr),24):
            for j in range(0,len(cc),24):
                def plot():
                    sub=mat[i:i+24,j:j+24];fig,ax=plt.subplots(figsize=(13,11));corr=title in ['Pearson','Spearman']
                    im=ax.imshow(sub,aspect='auto',cmap='coolwarm' if corr else 'viridis',vmin=-1 if corr else 0,vmax=1 if corr else None)
                    ax.set_xticks(range(sub.shape[1]),cc[j:j+24],rotation=90,fontsize=6);ax.set_yticks(range(sub.shape[0]),rr[i:i+24],fontsize=6)
                    ax.set_title(title+' · evaluación posterior a calibración');fig.colorbar(im,ax=ax)
                    eda.fig(fig,'',f'{prefix}_{title}_filas{i}_columnas{j}')
                eda.result_unit(['grafico_matriz',prefix,title,i,j,rr,cc],plot)
    mats={m:np.full((len(rows),len(destinations)),np.nan) for m in metrics}
    for i,a in enumerate(rows):
        for j,b in enumerate(destinations):
            result=pair(a,b,arrays[a])
            for m in metrics:mats[m][i,j]=result[m]
    for m,mat in mats.items():report(mat,rows,destinations,m)
    for lag in eda.cfg['mi_lags']:
        mat=np.full((len(features),len(destinations)),np.nan);counts=mat.copy();offset=0
        for c in collections:
            table=load(c,lag)
            for n in c['features']:
                a=c['family']+'::'+n;x=table[n].to_numpy()
                for j,b in enumerate(destinations):
                    result=pair(a,b,x,lag);mat[offset,j]=result['MI'];counts[offset,j]=result['n']
                offset+=1
        report(mat,features,destinations,f'LMI_rezago_{lag}s');report(counts,features,destinations,f'n_LMI_rezago_{lag}s')
    eda.table([dict(estimador='cuantiles de calibración',unidades='nats',condicion='r1(t-1)',
                   calibracion=int(train.sum()),evaluacion=int(test.sum()),embargo=300,
                   uso='descriptivo; no causalidad; LMI = MI con rezagos')],'',prefix+'_metodologia')


def finish_variable(eda):
    collection=save_feature_samples(eda)
    dependency_report(eda,eda.shared_meta,[collection],'dependencias_targets',True)
    dependency_report(eda,eda.shared_meta,[collection],'dependencias_familia',False)
    eda.publish_registry(dict(collection,complete=True))
    eda.table([dict(variable=eda.family,estado='completa',features=len(collection['features']))],'','estado_variable')
    finalize_cross_results(eda)
    return collection


def completed_collections(root):
    root=Path(root);collections=[]
    for family in VARIABLES:
        doc=json.loads((root/('02_'+family)/'registro_variable.json').read_text(encoding='utf-8'))
        if not doc.get('complete'):raise ValueError('Falta finalizar '+family)
        collections.append(doc)
    return collections


def collection_signature(collections):
    return hashlib.sha256(json.dumps([dict(family=c['family'],shared=c['shared_signature'],
        features=c['features'],samples=c['sample_signatures']) for c in collections],sort_keys=True).encode()).hexdigest()


def find_cross_results(root,signature):
    for family in VARIABLES:
        path=Path(root)/('02_'+family)/'general_disponible.json'
        if path.exists():
            doc=json.loads(path.read_text(encoding='utf-8'))
            if doc.get('complete') and doc['signature']==signature:
                try:
                    if all(signature_matches(EDA._file_signature(p),s) for p,s in doc['artifacts'].items()):return doc
                except (OSError,ValueError,pa.ArrowInvalid):pass
    return None


def finalize_cross_results(eda):
    # El último 02 calcula las relaciones cruzadas dentro de SU carpeta.
    # Si se corta, reejecutar ese 02 retoma cada par; 03 nunca calcula estadísticas.
    root=eda.root.parent
    try:collections=completed_collections(root)
    except (FileNotFoundError,ValueError):
        print('Variable guardada. Las matrices cruzadas se calcularán al terminar el último 02.',flush=True);return
    signature=collection_signature(collections)
    if find_cross_results(root,signature):
        print('Matrices cruzadas completas ya guardadas.',flush=True);return
    print('Última variable: guardando matrices cruzadas desde muestras existentes en',eda.root,flush=True)
    dependency_report(eda,eda.shared_meta,collections,'03_global')
    artifacts={str(p):eda._file_signature(p) for p in eda.root.glob('03_global_*') if p.suffix in ['.csv','.png']}
    eda._atomic_json(eda.root/'general_disponible.json',dict(complete=True,signature=signature,artifacts=artifacts))


def run_global(root):
    root=Path(root);meta=read_shared(root);collections=completed_collections(root);inventory=[]
    ready=find_cross_results(root,collection_signature(collections))
    if ready is None:raise ValueError('Faltan matrices cruzadas completas. Reejecutar la última celda del último notebook 02; se retoman sus pares guardados.')
    for family in VARIABLES:
        inventory.extend(dict(variable=family,archivo=str(p.relative_to(root)),bytes=p.stat().st_size)
                         for p in (root/('02_'+family)).rglob('*') if p.suffix in ['.csv','.png'])
    if not signature_matches(EDA._file_signature(meta['target_sample']),meta['artifacts'][meta['target_sample']]):raise ValueError('Muestra común modificada')
    cfg=meta['cfg'] | {'checkpoint_namespace':'03_','shared_signature':meta['signature']}
    eda=ModularEDA(meta['target_sample'],root,cfg)
    try:
        eda.table(inventory,'','03_inventario_resultados')
        for source,signature in ready['artifacts'].items():
            path=Path(source);destination=root/path.name
            def copy():
                partial=Path(str(destination)+'.partial');shutil.copy2(path,partial);partial.replace(destination);eda._artifact(destination)
            eda.result_unit(['copiar_resultado',source,signature],copy)
            if eda.cfg['show']:
                from IPython.display import Image,FileLink
                display(FileLink(str(destination)))
                if destination.suffix=='.png':display(Image(filename=str(destination)))
                else:
                    import html,itertools
                    with destination.open(encoding='utf-8-sig',newline='') as f:rows=list(itertools.islice(csv.reader(f),81))
                    display(HTML('<div style="max-height:450px;overflow:auto"><table>'+''.join('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in r)+'</tr>' for r in rows)+'</table></div>'))
        eda.table([dict(variable=c['family'],features=len(c['features']),carpeta=c['root']) for c in collections],'','03_resumen_variables')
        eda._atomic_json(root/'03_general_completo.json',dict(signature=meta['signature'],complete=True))
    finally:eda.close()


for _stage in ['p3','p5','p6']:
    setattr(ModularEDA,_stage,checkpointed(getattr(ModularEDA,_stage)))

ModularEDA.fourier=checkpointed(ModularEDA.fourier)
