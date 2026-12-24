import itertools,random
from campana import *
from concurrent.futures import ThreadPoolExecutor

def audit(stage):
    reg=pd.read_csv(REG)
    reg=reg[reg.etapa<=stage]
    assert reg.id_experimento.is_unique
    missing=reg[reg.estado!='ok']
    if len(missing):raise RuntimeError(missing.to_string())
    for path in reg.ruta_carpeta:
        for file in ['config.json','notebook.ipynb','resultados.csv','predicciones.parquet','log.txt']+[f'matriz_confusion_h{h}.png' for h in H]:assert (BASE/path/file).stat().st_size>0
    master=pd.read_csv(MASTER)
    z=master[master.split.isin(['test','val']) & (master.etapa<=stage)]
    assert set(reg.id_experimento)==set(z.id_experimento)
    assert not z.duplicated(['id_experimento','split','h','clases']).any()
    assert (z.groupby('id_experimento').size()==12).all()
    return z
def rank(d):
    a=d[d.split=='val'].sort_values(['log_loss','brier','id_experimento']).copy()
    a['rango']=a.groupby(['h','clases']).cumcount()+1
    return a.groupby(['id_experimento','forma_combinacion','kernels'],as_index=False).rango.mean().sort_values(['rango','id_experimento'])
def ranked_table(r):
    return '\n'.join(['| ID | Método | Kernels | Rango medio en validación |','|---|---|---|---:|']+[f'| {e.id_experimento} | {e.forma_combinacion} | {e.kernels} | {e.rango:.2f} |' for e in r.itertuples()])
def fold_predict(ks,mode,tr,cal,q,fold):
    path=CACHE/(f'fold{fold}_'+'+'.join(ks)+'_'+mode+'.npz')
    if path.exists():
        with np.load(path) as f:return dict(f)
    if mode=='voto':
        outputs=[fold_predict([k],'solo',tr,cal,q,fold) for k in ks]
        p={key:np.mean([out[key] for out in outputs],axis=0) for _,_,key in TASK}
    else:
        Y=data()[1]
        d,ix=nearest(ks,mode,tr,np.r_[cal,q])
        m=len(cal)
        par,_,_=grid(d[:m],ix[:m],Y[tr],Y[cal])
        p=grid(d[m:],ix[m:],Y[tr],None,par)[1]
        dump(path.with_suffix('.json'),par)
    np.savez(path,**p)
    return p
def fold_eval(e):
    folder=BASE/e['ruta_carpeta']
    if (folder/'folds.csv').exists():return read(folder/'folds.csv')
    T,Y,sp,_=data()
    allpred=[];rows=[];cfg={}
    for fold,f in enumerate([.50,.55,.60],1):
        t=int(len(Y)*f)
        tr=np.arange(336,t-1444)
        cal=np.arange(t-1442,t-2)
        q=np.arange(t,t+1440)
        assert tr[-1]+2<cal[0] and cal[-1]+2<q[0] and q[-1]<sp['val'][0]
        start=time.perf_counter()
        ks=e['kernels'].split('+');mode=e['forma']
        p=fold_predict(ks,mode,tr,cal,q,fold)
        parpath=CACHE/(f'fold{fold}_'+e['kernels']+'_'+mode+'.json')
        if mode=='voto':
            members={k:json.loads((CACHE/f'fold{fold}_{k}_solo.json').read_text()) for k in ks}
            cfg[fold]=members
            par={key:{'ponderacion':'promedio'} for _,_,key in TASK}
        else:
            par=json.loads(parpath.read_text())
            cfg[fold]=par
        elapsed=time.perf_counter()-start
        for h,c,key in TASK:
            stats,_=metric(yclass(Y[q,H.index(h)],c),p[key])
            row=rowinfo(e,h,c,'desarrollo',fold,len(tr),elapsed,par[key],stats)
            if mode=='voto':row['k']='+'.join(str(a[key]['k']) for a in members.values())
            rows.append(row)
        allpred.append(frame(q,p,f'desarrollo_{fold}'))
    dump(folder/'config_folds.json',cfg)
    pd.concat(allpred).to_parquet(folder/'predicciones_folds.parquet',index=False,compression='zstd',use_dictionary=['split'])
    save(folder/'folds.csv',rows)
    return rows
def consolidate():
    # Reconciliación idempotente después de actualizaciones incrementales.
    with LOCK:
        a=[]
        for e in read(REG):
            if e['estado']!='ok':continue
            for name in ('resultados.csv','folds.csv','wf.csv'):
                path=BASE/e['ruta_carpeta']/name
                if path.exists():a.extend(read(path))
        wf=BASE/'walk_forward'/'wf.csv'
        if wf.exists():a.extend(read(wf))
        refs=json.loads((BASE/'referencias.json').read_text())
        for j,r in enumerate(a,1):
            r['indice']=j
            if r['split'] in ['test','val']:
                r['mejora_vs_baseline']=float(refs[r['h']+'_'+r['clases']][r['split']])-float(r['log_loss'])
        assert len({tuple(r[k] for k in ['id_experimento','h','clases','split','fold','seed']) for r in a})==len(a)
        save(MASTER,a)
        (CACHE/'n.txt').write_text(str(len(a)))
def extensions(stage,r,z):
    modes=['concat','suma','voto']
    if stage==1:
        ks=r.kernels.tolist()
        top=list(itertools.combinations(ks[:15],2))
        rest=[x for x in itertools.combinations(ks,2) if x not in top]
        pairs=top+random.Random(42).sample(rest,9)
        return [(sorted(pair),mode) for pair in pairs for mode in modes],f'Se seleccionan las 105 parejas de los primeros 15 kernels y otras 9 entre los restantes con semilla 42. Los {len(ks)} individuales producirían {len(ks)*(len(ks)-1)//2} parejas antes de aplicar los tres métodos.'
    if stage==2:
        singles=rank(z[z.etapa==1]).kernels.tolist()
        pairs=list(dict.fromkeys(r.kernels))[:6]
        cand=set()
        for pair in pairs:
            for k in singles[:5]:
                ks=tuple(sorted(set(pair.split('+')+[k])))
                if len(ks)==3:cand.add(ks)
        for k in singles[:15]:
            ks=tuple(sorted(set(pairs[0].split('+')+[k])))
            if len(ks)==3:cand.add(ks)
        return [(list(t),m) for t in sorted(cand) for m in modes],f'Se evalúan {len(cand)} triples distintos. Se extienden las primeras seis parejas distintas con los primeros cinco individuales y se realiza búsqueda codiciosa sobre la primera pareja con los primeros 15. Cada terna se prueba con los tres métodos.'
    return greedy(stage,r,z)
def greedy(stage,r,z):
    if stage>=5:return [],'Se alcanza el límite de cinco componentes.'
    allrows=pd.read_csv(MASTER)
    dev=allrows[allrows.split=='desarrollo']
    v=z[z.split=='val']
    parents=rank(z[z.etapa==stage-1]).head(30)
    candidates=[]
    for child in r.head(30).itertuples():
        for a in parents.itertuples():
            if not set(a.kernels.split('+'))<set(child.kernels.split('+')) or a.forma_combinacion!=child.forma_combinacion:continue
            for c in [2,3]:
                def losses(df,eid):return df[(df.id_experimento==eid)&(df.clases==c)].set_index(['h','fold']).log_loss.sort_index()
                val=losses(v,a.id_experimento)-losses(v,child.id_experimento)
                f=losses(dev,a.id_experimento)-losses(dev,child.id_experimento)
                wins=(f>0).groupby(level=0).sum()
                candidates.append(dict(padre=a.id_experimento,hijo=child.id_experimento,clases=c,**{f'mejora_h{h}':val.loc[(h,0)] for h in H},**{f'folds_h{h}':wins[h] for h in H},continua=bool((val>0).all() and (wins>=2).all())))
    if candidates:save(BASE/f'continuidad_{stage}.csv',candidates)
    winners=list(dict.fromkeys(e['hijo'] for e in candidates if e['continua']))
    if not winners:return [],f'Se detiene en {stage} componentes. De {len(candidates)} contrastes con subconjuntos del mismo método entre los 30 primeros de ambas etapas, ninguno mejoró los tres horizontes en validación y en al menos dos cortes por horizonte dentro del mismo esquema.'
    singles=rank(z[z.etapa==1]).kernels.tolist()
    ks=r.set_index('id_experimento').loc[winners[0]].kernels.split('+')
    return [(sorted(ks+[k]),method) for k in singles[:15] if k not in ks for method in ['concat','suma','voto']],f'Pasan {len(winners)} candidatos. Se extiende {winners[0]} con cada miembro nuevo del top 15 individual.'
def close(stage):
    verificar()
    z=audit(stage)
    r=rank(z[z.etapa==stage])
    r.to_csv(BASE/f'ranking_etapa_{stage}.csv',index=False)
    reg={e['id_experimento']:e for e in read(REG)}
    top=[reg[k] for k in r.head(30).id_experimento]
    # Cada memoria individual se prepara una sola vez antes del promedio.
    first=[e for e in top if e['forma']!='voto']
    votes=[e for e in top if e['forma']=='voto']
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,_ in enumerate(pool.map(fold_eval,first),1):print('Robustez',stage,i,flush=True)
    for i,e in enumerate(votes,1):
        fold_eval(e)
        print('Promedio',stage,i,flush=True)
    consolidate()
    df=pd.read_csv(MASTER)
    robust=df[(df.etapa==stage)&(df.split=='desarrollo')]
    assert len(robust)==len(top)*18
    stats=robust.groupby(['id_experimento','h','clases'])[['log_loss','brier','macro_f1','balanced_acc','recall','recall_baja','recall_neutral','recall_sube']].agg(['mean','std'])
    stats.columns=['_'.join(t) for t in stats.columns]
    stats.to_csv(BASE/f'robustez_etapa_{stage}.csv')
    entries,why=extensions(stage,r,z)
    (BASE/f'resumen_etapa_{stage}.md').write_text(f'# Etapa {stage}\n\n{len(r)} experimentos completos. Se verificaron los seis objetivos en validación y test, sus carpetas y la unicidad de las filas. Los {len(top)} primeros se volvieron a ajustar con tres orígenes móviles de desarrollo. El archivo de robustez da media y desvío muestral por objetivo.\n\n{why}\n\n'+ranked_table(r)+'\n',encoding='utf8')
    if entries:register(stage+1,entries)
    print('Cierre',stage,len(entries),why,flush=True)
if __name__=='__main__': close(int(sys.argv[1]))
