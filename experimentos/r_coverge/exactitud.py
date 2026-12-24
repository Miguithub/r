"""Auditoría de aproximación en validación. Nunca interviene en la selección."""
from etapas import *
from scipy.spatial.distance import cdist
def audit_neighbors(stage):
    verificar()
    _,Y,sp,_=data()
    tr=sp['train'];q=sp['val'][::60]
    r=pd.read_csv(BASE/f'ranking_etapa_{stage}.csv')
    reg={e['id_experimento']:e for e in read(REG)}
    rows=[]
    for eid in r[r.forma_combinacion!='voto'].head(15 if stage==1 else 5).id_experimento:
        e=reg[eid]
        keys=e['kernels'].split('+');mode=e['forma']
        params=json.loads((BASE/e['ruta_carpeta']/'config.json').read_text())['parametros']
        d,ix=nearest(keys,mode,tr,q)
        feats=[vector(k,int(tr[0]),int(tr[-1])+1,int(q[-1])+1) for k in keys]
        if mode=='concat':
            x=np.column_stack(feats)
            mat=cdist(x[q],x[tr])
        else:
            mat=0
            for k,x in zip(keys,feats):
                delta=cdist(x[q],x[tr])
                mat=mat+(delta**2/2 if catalog()[k]['distancia']=='coseno' else delta)
        near=np.argpartition(mat,199,axis=1)[:,:200]
        dist=np.take_along_axis(mat,near,axis=1)
        order=dist.argsort(axis=1)
        near=np.take_along_axis(near,order,axis=1)
        dist=np.take_along_axis(dist,order,axis=1)
        hit=(np.take_along_axis(mat,ix,axis=1)<=dist[:,199:]+1e-9).mean()
        _,exact,_=grid(dist,near,Y[tr],None,params)
        _,approx,_=grid(d,ix,Y[tr],None,params)
        for h,c,key in TASK:
            y=yclass(Y[q,H.index(h)],c)
            a,_=metric(y,approx[key]);b,_=metric(y,exact[key])
            rows.append(dict(id_experimento=eid,kernels=e['kernels'],forma=mode,h=h,clases=c,n=a['n'],d=sum(u.shape[1] for u in feats),fraccion_top200=hit,log_loss_exacto=b['log_loss'],log_loss_busqueda=a['log_loss'],cambio_prediccion=(approx[key].argmax(1)!=exact[key].argmax(1)).mean()))
        print(eid,hit,flush=True)
    save(BASE/f'auditoria_vecinos_{stage}.csv',rows)
if __name__=='__main__': audit_neighbors(int(sys.argv[1]))
