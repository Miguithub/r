"""El holdout se calcula una sola vez después de registrar los finalistas."""
from etapas import *
from scipy.spatial.distance import cdist
WF=BASE/'walk_forward'
def choose(z):
    vals=z[z.split=='val'].sort_values(['log_loss','brier','id_experimento'])
    rows=[]
    for h,c,key in TASK:
        a=vals[(vals.h==h)&(vals.clases==c)]
        for group,b in [('control',a[a.etapa==0]),('individual',a[a.etapa==1]),('compuesto',a[a.etapa>=2])]:
            r=b.iloc[0]
            rows.append(dict(h=h,clases=c,grupo=group,id_experimento=r.id_experimento,metodo=r.forma_combinacion,kernels=r.kernels,log_loss_val=r.log_loss,ganador_knn=int(group!='control' and r.id_experimento==a[a.etapa>0].iloc[0].id_experimento)))
    return pd.DataFrame(rows)
def exact(keys,mode,tr,q,params):
    # Contraste de sensibilidad en paralelo con el protocolo principal congelado.
    Y=data()[1]
    xx=[vector(k,int(tr[0]),int(tr[-1])+1,int(q[-1])+1) for k in keys]
    if mode=='concat':xx=[np.column_stack(xx)]
    bank=[x[tr] for x in xx]
    D=[];I=[]
    for j in range(0,len(q),48):
        total=0
        for k,x,b in zip(keys,xx,bank):
            d=cdist(x[q[j:j+48]],b)
            total=total+(d*d/2 if mode!='concat' and catalog()[k]['distancia']=='coseno' else d)
        ii=total.argpartition(199,axis=1)[:,:200]
        ds=np.take_along_axis(total,ii,axis=1)
        order=ds.argsort(axis=1)
        D.append(np.take_along_axis(ds,order,axis=1))
        I.append(np.take_along_axis(ii,order,axis=1))
    return grid(np.vstack(D),np.vstack(I),Y[tr],None,params)[1]
def holdout():
    verificar()
    reg={e['id_experimento']:e for e in read(REG)}
    stage=max(int(e['etapa']) for e in reg.values())
    assert stage>=3 and (BASE/f'resumen_etapa_{stage}.md').exists()
    z=audit(stage)
    selected=choose(z)
    path=BASE/'finalistas.csv'
    if path.exists():assert selected.to_csv(index=False)==pd.read_csv(path,float_precision='round_trip').to_csv(index=False)
    else:selected.to_csv(path,index=False)
    WF.mkdir(exist_ok=True)
    T,Y,sp,X=data()
    blocks=np.array_split(sp['wf'],3)
    # Los controles se calculan primero. Se conserva la predicción por bloque para reanudar.
    cfg={k:json.loads((BASE/e['ruta_carpeta']/'config.json').read_text())['parametros'] for k,e in reg.items()}
    rows=[];stored={}
    for i,q in enumerate(blocks,1):
        tr=np.arange(336,q[0]-2)
        assert T[tr[-1]]+3600000<=T[q[0]]
        def predict(eid,full=False):
            e=reg[eid];keys=e['kernels'].split('+');mode=e['forma']
            dest=WF/(f'{eid}_{i}'+('_exacto' if full else '')+'.npz')
            if dest.exists():
                with np.load(dest) as saved:return dict(saved)
            if mode=='voto':
                mem=[predict(next(k for k,v in reg.items() if v['kernels']==kernel and v['forma']=='solo'),full) for kernel in keys]
                p={key:np.mean([el[key] for el in mem],axis=0) for _,_,key in TASK}
            elif full:
                if sum(catalog()[k]['dimension'] for k in keys)<=6 and mode!='suma':p=predict(eid)
                else:p=exact(keys,mode,tr,q,cfg[eid])
            else:p=compute(keys,mode,tr,q,cfg[eid],'wf')[1]
            np.savez(dest,**p)
            return p
        for eid,b in selected.groupby('id_experimento'):
            start=time.perf_counter()
            p=predict(eid)
            e=reg[eid]
            pe=predict(eid,True) if e['forma']!='control' else p
            elapsed=time.perf_counter()-start
            for r in b.itertuples():
                h,c=r.h,r.clases;key=f'{h}_{c}'
                y=yclass(Y[q,H.index(h)],c)
                st,_=metric(y,p[key])
                row=rowinfo(e,h,c,'wf_bloque',i,len(tr),elapsed,cfg[eid][key],st)
                rows.append(row)
                stored.setdefault((eid,h,c,r.grupo),[]).append((q,y,p[key],pe[key]))
            print('WF',i,eid,round(elapsed,2),flush=True)
    out=[];frames=[]
    for (eid,h,c,group),runs in stored.items():
        ix=np.concatenate([x[0] for x in runs])
        y=np.concatenate([x[1] for x in runs])
        p=np.vstack([x[2] for x in runs]); pe=np.vstack([x[3] for x in runs])
        st,cm=metric(y,p)
        se,_=metric(y,pe)
        row=rowinfo(reg[eid],h,c,'wf',0,'variable',sum(r['tiempo_seg'] for r in rows if r['id_experimento']==eid and r['h']==h and r['clases']==c),cfg[eid][f'{h}_{c}'],st)
        rows.append(row)
        out.append(dict(id_experimento=eid,grupo=group,h=h,clases=c,**st,log_loss_exacto=se['log_loss'],macro_f1_exacto=se['macro_f1'],balanced_acc_exacto=se['balanced_acc'],recall_exacto=se['recall'],cambio_decision=(p.argmax(1)!=pe.argmax(1)).mean()))
        frames.append(pd.DataFrame(dict(t_utc_ms=T[ix],id_experimento=eid,grupo=group,h=h,clases=c,y=y,pred=p.argmax(1),pred_exacto=pe.argmax(1),p_baja=p[:,0],p_neutral=p[:,1] if c==3 else np.nan,p_sube=p[:,-1],p_baja_exacto=pe[:,0],p_neutral_exacto=pe[:,1] if c==3 else np.nan,p_sube_exacto=pe[:,-1])))
    for row in rows:
        s=next(r for r in rows if r['forma_combinacion']=='control' and all(r[k]==row[k] for k in ('h','clases','split','fold')))
        row['mejora_vs_baseline']=s['log_loss']-row['log_loss']
    save(WF/'wf.csv',rows)
    pd.concat(frames).to_parquet(WF/'predicciones_wf.parquet',index=False,compression='zstd')
    pd.DataFrame(out).to_csv(BASE/'veredicto_wf.csv',index=False)
    consolidate()
    print('Holdout cerrado',len(rows),flush=True)
if __name__=='__main__':holdout()
