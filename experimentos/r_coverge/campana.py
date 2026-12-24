import sys,traceback,contextlib,io,time,csv
from filelock import FileLock
from motor import *
from matrices import guarda
from datos import check
REG=BASE/'02_registro.csv'
MASTER=BASE/'TABLA_MAESTRA.csv'
LOCK=FileLock(str(CACHE/'registro.lock'),timeout=180)
def read(p):return list(csv.DictReader(open(p,encoding='utf8',newline='')))
def save(p,rows,append=False):
    path=p if append else p.with_suffix('.partial')
    with path.open('a' if append else 'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        if f.tell()==0:w.writeheader()
        w.writerows(rows)
    if path!=p:
        for attempt in range(200):
            try:
                path.replace(p)
                break
            except PermissionError:
                if attempt==199: raise
                time.sleep(.05)
def register(stage,entries):
    with LOCK:
        reg=read(REG) if REG.exists() else []
        seen={(e['kernels'],e['forma']) for e in reg}
        for j,(keys,mode) in enumerate(entries):
            ks='+'.join(keys)
            if (ks,mode) in seen:continue
            num=len(reg)+1
            eid=f'EXP_{num:04d}'
            folder=['controles','etapa_1_individuales','etapa_2_dobles','etapa_3_triples_y_mas'][min(stage,3)]
            reg.append(dict(id_experimento=eid,etapa=stage,kernels=ks,forma=mode,worker_id=0 if stage==0 else 1+j%2,estado='pendiente',ruta_carpeta=f'{folder}/{eid}_{ks}_{mode}'))
            seen.add((ks,mode))
        save(REG,reg)
def mark(eid,status,rows=None):
    with LOCK:
        reg=read(REG)
        e=next(e for e in reg if e['id_experimento']==eid)
        if status=='corriendo' and e['estado']!='pendiente':return False
        if rows:
            n=int((CACHE/'n.txt').read_text()) if (CACHE/'n.txt').exists() else 0
            for i,row in enumerate(rows):row['indice']=n+i+1
            save(MASTER,rows,True)
            (CACHE/'n.txt').write_text(str(n+len(rows)))
        e['estado']=status
        save(REG,reg)
        return True
def rowinfo(e,h,c,split,fold,ntr,tim,par,stats):
    keys=e['kernels'].split('+')
    spec=[catalog()[k] for k in keys if k in catalog()]
    k=par.get('k','')
    w=par.get('ponderacion','promedio' if e['forma']=='voto' else '')
    name=f"{h}_knn_{e['kernels']}_k{k}_{w}_s042" if k else f"{h}_{e['forma']}_{e['kernels']}_s042"
    if e['forma']=='voto':
        kp=[json.loads((CACHE/(z+'.json')).read_text())[f'{h}_{c}'] for z in keys]
        k='+'.join(str(a['k']) for a in kp)
    r=dict(indice=0,id_experimento=e['id_experimento'],nombre_modelo=name,modelo_id=f"{name}_{e['forma']}_{c}",etapa=e['etapa'],kernels=e['kernels'],n_kernels=len(spec),forma_combinacion=e['forma'],k=k,ponderacion=w,bw=par.get('bw',''),escalado='+'.join(str(a['escalado']) for a in spec),ventana='+'.join(str(a['ventana']) for a in spec),h=h,clases=c,split=split,seed=42,fold=fold,**{'fit:N':ntr},metrica_principal_val='',metrica_principal_test='',**stats,mejora_vs_baseline='',tiempo_seg=round(tim,4),ruta_carpeta=e['ruta_carpeta'])
    if (BASE/'referencias.json').exists() and split in ('test','val'):
        ref=json.loads((BASE/'referencias.json').read_text())[f'{h}_{c}']
        r['mejora_vs_baseline']=ref[split]-r['log_loss']
    return r

def frame(q,pred,splits):
    T,Y,_,_=data()
    cols={'t_utc_ms':T[q],'split':splits}
    for h,c,key in TASK:
        cols['y_'+key]=yclass(Y[q,H.index(h)],c).astype('int8')
        cols['pred_'+key]=pred[key].argmax(1).astype('int8')
        for j in range(c):cols[f'p_{key}_{j}']=pred[key][:,j]
    return pd.DataFrame(cols)
def run_one(e,persist=False):
    start=time.perf_counter()
    folder=BASE/e['ruta_carpeta']
    T,Y,sp,_=data()
    tr=sp['train']
    v,t=sp['val'],sp['test']
    q=np.r_[v,t]
    keys=e['kernels'].split('+')
    par,prob,candidates=compute(keys,e['forma'],tr,q)
    seconds=time.perf_counter()-start
    rows=[];cms={}
    for h,c,key in TASK:
        for split,s,ix in [('val',slice(0,len(v)),v),('test',slice(len(v),None),t)]:
            stats,cm=metric(yclass(Y[ix,H.index(h)],c),prob[key][s])
            if split=='test':cms[key]=cm
            rows.append(rowinfo(e,h,c,split,0,len(tr),seconds,par[key],stats))
        for r in rows[-2:]:
            r['metrica_principal_val']=rows[-2]['log_loss']
            r['metrica_principal_test']=rows[-1]['log_loss']
    if persist:
        folder.mkdir(parents=True,exist_ok=True)
        if e['forma']=='solo':
            dump(CACHE/(keys[0]+'.json'),par)
            np.savez(CACHE/(keys[0]+'.npz'),**prob)
        config=dict(e,estado='ok',md5=MD5,file_id=ID,seed=42,split=[.65,.15,.15,.05],parametros=par,anclas_min=30,horizontes_min=list(H),variables=[catalog()[k] for k in keys if k in catalog()])
        if e['forma']=='voto':config['miembros']={k:json.loads((CACHE/(k+'.json')).read_text()) for k in keys}
        dump(folder/'config.json',config)
        if candidates:save(folder/'grilla_val.csv',candidates)
        frame(q,prob,np.where(np.arange(len(q))<len(v),'val','test')).to_parquet(folder/'predicciones.parquet',index=False,compression='zstd',use_dictionary=['split'])
        guarda(folder,cms)
        save(folder/'resultados.csv',rows)
    print(e['id_experimento'],e['kernels'],e['forma'])
    print(pd.DataFrame(rows)[['h','clases','split','n','k','ponderacion','log_loss','macro_f1','balanced_acc','recall']].to_string(index=False))
    return rows

@functools.lru_cache(None)
def verified(path,size,mtime):
    return check()
def verificar():
    f=Path(os.environ.get('BTC_PARQUET',Path.home()/'Downloads'/NAME))
    if not f.exists(): f=check()
    st=f.stat()
    verified(str(f),st.st_size,st.st_mtime_ns)
    assert json.loads((BASE/'00_dataset_check.json').read_text())['md5']==MD5
    return MD5

def replica(eid,persist=False):
    e=next(e for e in read(REG) if e['id_experimento']==eid)
    if not (CACHE/'X.npz').exists():
        import datos,vectores
        datos.main();vectores.build()
    if not persist and e['forma']=='voto':
        prior=read(REG)
        for k in e['kernels'].split('+'):
            if not (CACHE/(k+'.npz')).exists():
                item=next(t for t in prior if t['kernels']==k and t['forma']=='solo')
                sp=data()[2]
                par,pred,_=compute([k],'solo',sp['train'],np.r_[sp['val'],sp['test']])
                np.savez(CACHE/(k+'.npz'),**pred);dump(CACHE/(k+'.json'),par)
    return run_one(e,persist)
def notebook(eid=None):
    sources=["""from pathlib import Path
import sys
raiz = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'campana.py').is_file())
sys.path.insert(0, str(raiz))
from campana import verificar, replica
print('MD5 verificado', verificar())""",
        f"""resultados = replica('{eid or "EXP_0008"}', persist=globals().get('guardar_lote', False))"""]
    ns={'guardar_lote':True}
    cells=[]
    for j,src in enumerate(sources,1):
        outs=[]
        if eid:
            out=io.StringIO()
            with contextlib.redirect_stdout(out):exec(compile(src,f'<{eid}:{j}>','exec'),ns)
            outs.append(dict(output_type='stream',name='stdout',text=out.getvalue()))
        cells.append(dict(id=f'celda{j}',cell_type='code',execution_count=j if eid else None,metadata={},outputs=outs,source=src))
    nb=dict(cells=cells,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),nbformat=4,nbformat_minor=5)
    return nb,ns.get('resultados')
def worker(stage,worker_id,shard=0,total=1):
    verificar()
    jobs=[e for e in read(REG) if int(e['etapa'])==stage and int(e['worker_id'])==worker_id][shard::total]
    for e in jobs:
        eid=e['id_experimento']
        if not mark(eid,'corriendo'):continue
        folder=BASE/e['ruta_carpeta']
        folder.mkdir(parents=True,exist_ok=True)
        try:
            nb,rows=notebook(eid)
            dump(folder/'notebook.ipynb',nb)
            (folder/'log.txt').write_text('\n'.join(c['outputs'][0]['text'] for c in nb['cells']),encoding='utf8')
            mark(eid,'ok',rows)
            print(eid,'ok',rows[0]['tiempo_seg'],flush=True)
        except Exception:
            msg=traceback.format_exc()
            (folder/'log.txt').write_text(msg,encoding='utf8')
            print(msg,flush=True)
            mark(eid,'error')
def controls_first():
    register(0,[([s],'control') for s in BASES])
    dump(BASE/'plantilla_knn.ipynb',notebook()[0])
    worker(0,0)
    df=pd.read_csv(MASTER)
    refs={}
    assert len(df.query('etapa==0'))==len(BASES)*12
    for h,c,key in TASK:
        z=df.query('etapa==0 and h==@h and clases==@c')
        best=z.query('split=="val"').sort_values(['log_loss','brier']).iloc[0]
        refs[key]=dict(nombre=best.kernels,val=float(best.log_loss),test=float(z.query('kernels==@best.kernels and split=="test"').log_loss.iloc[0]))
    dump(BASE/'referencias.json',refs)
    register(1,[([s],'solo') for s in catalog()])
if __name__=='__main__':
    sys.modules['campana']=sys.modules[__name__]
    if sys.argv[1]=='init':controls_first()
    else:worker(*map(int,sys.argv[1:]))
