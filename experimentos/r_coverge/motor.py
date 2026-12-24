"""Cálculos de la campaña. Ventanas cerradas, consulta histórica y evaluación."""
import functools
from scipy.spatial import cKDTree
from scipy.special import softmax
from scipy.optimize import minimize
from vectores import *
from voto import grid

@functools.lru_cache(1)
def data():
    d=pd.read_parquet(CACHE/'bloques.parquet',columns=['t','y10','y15','y30'])
    return d.t.to_numpy(),d[['y10','y15','y30']].to_numpy(),parts(len(d)),np.load(CACHE/'X.npz')
@functools.lru_cache(1)
def catalog():
    return pd.read_csv(BASE/'01_kernels.csv').set_index('kernel').to_dict('index')
@functools.lru_cache(14)
def vector(k,start,stop,last):
    spec=catalog()[k]
    X=data()[3][spec['vector']][:last].astype(float)
    tr=X[start:stop]
    if spec['escalado']=='z':
        X=(X-tr.mean(0))/np.maximum(tr.std(0),1e-12)
    if spec['escalado']=='robusto':
        q1,med,q3=np.percentile(tr,[25,50,75],axis=0)
        X=(X-med)/np.where(q3-q1>1e-12,q3-q1,np.maximum(tr.std(0),1e-12))
    if spec['distancia']=='coseno':
        X/=np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-14)
    if spec['distancia']=='mahalanobis':
        w,Q=np.linalg.eigh(np.cov(X[start:stop].T))
        X=X@(Q/np.sqrt(np.maximum(w,.001)))
    # Escala RMS por kernel para que el número de columnas no decida el peso.
    return (X/max(np.linalg.norm(X[start:stop].std(0)),1e-12)).astype('float32')

def nearest(keys,mode,tr,q):
    vs=[vector(k,int(tr[0]),int(tr[-1])+1,int(q[-1])+1) for k in keys]
    xx=np.column_stack(vs) if len(vs)>1 else vs[0]
    bank=xx[tr]
    query=xx[q]
    # Para vectores altos la preselección aproximada es común a las dos fusiones.
    approx=bank.shape[1]>6
    if approx:
        W=np.linalg.eigh(np.cov(bank.T))[1][:,-4:].astype('float32')
        b,z=bank@W,query@W
    else:b,z=bank,query
    shortlist=320 if approx or mode=='suma' else 200
    ds,ix=cKDTree(b,leafsize=48).query(z,shortlist,workers=2)
    if shortlist==200:
        if mode=='solo' and catalog()[keys[0]]['distancia']=='coseno':
            ds=ds**2/2
        return ds.astype('float32'),ix.astype('int32')
    result=np.empty((len(q),200),np.float32)
    indices=np.empty((len(q),200),np.int32)
    blocks=[v[tr] for v in vs] if mode=='suma' else [bank]
    qq=[v[q] for v in vs] if mode=='suma' else [query]
    for start in range(0,len(q),256):
        s=slice(start,start+256);ii=ix[s]; total=0
        for j,(v,r) in enumerate(zip(blocks,qq)):
            delta=v[ii]-r[s,None,:]
            dsq=np.einsum('ijk,ijk->ij',delta,delta)
            if mode!='concat' and catalog()[keys[j]]['distancia']=='coseno':
                total=total+dsq/2
            else: total=total+np.sqrt(dsq)
        order=total.argsort(axis=1)[:,:200]
        result[s]=np.take_along_axis(total,order,axis=1)
        indices[s]=np.take_along_axis(ii,order,axis=1)
    return result,indices

def metric(y,p):
    c=p.shape[1]
    ix=y>=0
    y,p=y[ix],p[ix].astype(float)
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6)
    yh=p.argmax(1)
    cm=np.bincount(y*c+yh,minlength=c*c).reshape(c,c)
    hits=cm.diagonal()
    rec=hits/cm.sum(1)
    f1=2*hits/(cm.sum(1)+cm.sum(0))
    err=np.eye(c)[y]-p
    res=err[:,-1] if c==2 else err[:,-1]-err[:,0]
    brier=(err**2).sum(1).mean()
    return dict(n=len(y),log_loss=-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean(),macro_f1=f1.mean(),balanced_acc=rec.mean(),recall=rec.min(),recall_baja=rec[0],recall_neutral=rec[1] if c==3 else None,recall_sube=rec[-1],brier=brier,rmse=np.sqrt(brier/c),mae=np.abs(err).mean(),durbin_watson=np.diff(res).dot(np.diff(res))/res.dot(res)),cm

def logit(x,obs,test,c):
    ok=obs>=0
    x=x[ok]; y=np.eye(c)[obs[ok]]
    def score(a):
        w=a.reshape(x.shape[1],c)
        p=softmax(x@w,axis=1)
        return -(y*np.log(np.maximum(p,1e-15))).sum()+.5*(w[1:]**2).sum(),(x.T@(p-y)+np.r_[w[:1]*0,w[1:]]).ravel()
    opt=minimize(score,np.zeros(x.shape[1]*c),jac=True,method='L-BFGS-B',options={'maxiter':250})
    if not opt.success:print('logit',opt.message)
    return softmax(test@opt.x.reshape(x.shape[1],c),axis=1)

BASES=['mayoria','persistencia','azar','frecuencia','logit','protoE','protoC']
def controls(model,tr,q,params=None):
    _,Y,_,X=data()
    pred={}
    if model in BASES[4:]:
        cols=['fotoMulti','rrseq10','rvvseq10','flujo30','volumen30','hora','fourier','dia','lags']
        x=np.column_stack([X[k] for k in cols]).astype(float)
        x=np.clip((x-x[tr].mean(0))/np.maximum(x[tr].std(0),1e-12),-8,8)
        x=np.column_stack([np.ones(len(x)),x])
    if model=='persistencia':
        rr=pd.read_parquet(CACHE/'bloques.parquet',columns=['rr_'+str(i) for i in range(30)]).to_numpy()
    par={} if params is None else params
    for h,c,key in TASK:
        y=yclass(Y[tr,H.index(h)],c)
        freq=np.bincount(y[y>=0],minlength=c);freq=freq/freq.sum()
        if model=='logit': p=logit(x[tr],y,x[q],c)
        elif model=='frecuencia':p=np.tile(freq,(len(q),1))
        elif model.startswith('proto'):
            centers=np.stack([x[tr[y==i],1:].mean(0) for i in range(c)])
            z=x[q,1:]
            if model=='protoE':dist=np.linalg.norm(z[:,None,:]-centers,axis=2)
            else:dist=1-z@centers.T/np.maximum(np.outer(np.linalg.norm(z,axis=1),np.linalg.norm(centers,axis=1)),1e-12)
            if params is None:
                val=data()[2]['val']
                assert np.array_equal(q[:len(val)],val)
                real=yclass(Y[val,H.index(h)],c)
                def criterion(t):
                    p=softmax(-dist[:len(val)]/t,axis=1)
                    a,_=metric(real,p)
                    return a['log_loss'],a['brier']
                par[key]={'bw':float(min(np.logspace(-3,3,19),key=criterion))}
            p=softmax(-dist/par[key]['bw'],axis=1)
        else:
            if model=='mayoria': labels=np.full(len(q),freq.argmax())
            elif model=='azar':labels=np.random.default_rng(42+h+c).choice(c,size=len(q),p=freq)
            elif model=='persistencia':
                labels=yclass(rr[q,-h:].sum(1),c)
                labels[labels<0]=freq.argmax()
            else: raise ValueError(model)
            p=np.eye(c)[labels]
        pred[key]=p
        par.setdefault(key,{})
    return par,pred,[]

def compute(keys,mode,tr,q,params=None,scope='regular'):
    T,Y,sp,X=data()
    assert T[q[0]]-T[tr[-1]]>=3600000 and np.isfinite(Y[tr]).all()
    if mode=='control': return controls(keys[0],tr,q,params)
    if mode=='voto':
        outputs=[]
        for k in keys:
            if scope=='regular':
                with np.load(CACHE/(k+'.npz')) as ind: outputs.append(dict(ind))
            else:
                pp=json.loads((CACHE/(k+'.json')).read_text())
                outputs.append(compute([k],'solo',tr,q,pp,scope)[1])
        return {key:{} for _,_,key in TASK},{key:np.mean([pred[key] for pred in outputs],axis=0) for _,_,key in TASK},[]
    d,idx=nearest(keys,mode,tr,q)
    if params is not None:return grid(d,idx,Y[tr],None,params)
    val=sp['val'];m=len(val)
    assert np.array_equal(q[:m],val)
    par,out,rows=grid(d[:m],idx[:m],Y[tr],Y[val])
    test=grid(d[m:],idx[m:],Y[tr],None,par)[1]
    return par,{k:np.vstack([out[k],test[k]]) for k in out},rows
