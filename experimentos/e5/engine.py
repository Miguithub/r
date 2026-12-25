"""E5 CPU research engine for Python and Jupyter."""
# %% Configuration and input validation
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import lightgbm as lgb
from scipy.special import ndtri, softmax
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, balanced_accuracy_score, log_loss
from threadpoolctl import threadpool_limits

NAME = 'BTCUSDT-1s-merged-2023-04-to-2026-10.parquet'
RAW_SHA = 'b7a6a9c94c1a2a87a98a1db58e10e3b1c929e8f7057b6e21d7e9b9f7f5823be7'
PACK_SHA = 'fac7e28464eef1b71bd4887c28db676763202292022fb796a9f302c4f6bfa87e'
H = (600,900,1800)
# Anchor indices count half-hour closes. END is exclusive.
T, END, EV, GAP = 7200,40870,34136,51
FIRST_MS = 1680307200000
# Block 1 supplies out-of-sample predictions for the first weight and threshold fits.
FOLDS = np.array_split(np.arange(EV,END),4)
START = int(FOLDS[1][0])
SEED = 25122026
BARS = (END+1)*1800
METHODS = ['Baseline · individual features + II','1 Regime specialists','2 Order flow and price divergence','3 Cross-scale agreement','4 Ensemble','5 Adaptive threshold']
POOL = ['baseline','specialists','divergences','multiscale','logit','flow']
LGB = dict(objective='binary',metric='None',learning_rate=.06,max_depth=3,
    num_leaves=8,min_data_in_leaf=120,max_bin=63,lambda_l2=8.,feature_fraction=1.,
    bagging_fraction=1.,bagging_freq=0,num_threads=2,force_col_wise=True,
    deterministic=True,seed=SEED,device_type='cpu',verbosity=-1,max_cat_to_onehot=49)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()

def write_json(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
    tmp.replace(path)

def save_cache(path,**arrays):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**arrays)
    tmp.replace(path)
    write_json(path.with_suffix('.sha.json'),dict(sha256=sha(path)))

def valid_cache(path):
    chk = path.with_suffix('.sha.json')
    return path.is_file() and chk.is_file() and json.loads(chk.read_text())['sha256']==sha(path)

def clock(i):
    return pd.to_datetime(FIRST_MS+(i+1)*1800000,unit='ms',utc=True)

def inputs(raw,pack):
    if not raw.is_file() or not pack.is_file():
        raise FileNotFoundError(f"Check the Parquet and feature package paths. Parquet {raw} | package {pack}")
    print('Verifying the full Parquet file and the 05/E4 feature package…',flush=True)
    if raw.stat().st_size!=5490398195 or sha(raw)!=RAW_SHA or sha(pack)!=PACK_SHA:
        raise ValueError('The Parquet file or feature package differs from the version used in E5.')
    par=pq.ParquetFile(raw)
    assert (par.metadata.num_rows,par.metadata.num_columns)==(113184000,14)
    assert par.schema_arrow.metadata[b'symbol']==b'BTCUSDT'
    with np.load(pack,allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    info=json.loads(str(a.pop('info')))
    assert info['source_sha256']==RAW_SHA==info['plan']['source_sha256']
    assert info['plan']['train_cutoff_utc_ms'] < clock(EV-GAP).value//10**6
    for src in info['plan']['pairs']:
        assert src['reference_end_exclusive_ms']==src['band_start_ms']<src['band_end_exclusive_ms']<=src['start_ms']
    for h in H:
        spans=[x for x in info['origins'] if x['h']==h]
        assert all(x['maturity_ms']<x['first_ms'] for x in spans)
        assert spans[0]['start']<=T and spans[-1]['end_exclusive']>=END
        assert all(u['end_exclusive']==v['start'] for u,v in zip(spans,spans[1:]))
    assert np.array_equal(a['anchor'],np.arange(T,END))
    assert all(np.isfinite(x).all() for x in a.values())
    return par,a,info

# %% Feature panel from one-second data
def aggregate(par):
    cols=['timestamp_utc','close_timestamp_utc','available_at_utc','close',
          'volume_base','taker_buy_base','taker_sell_base','trade_count']
    # Each batch ends on a ten-second boundary. The last batch ends exactly at the cutoff.
    batch=355400
    assert BARS%batch==0 and batch%10==0 and BARS==73567800
    bars=np.empty((5,BARS//10),dtype='f8')
    stream=par.iter_batches(batch_size=batch,columns=cols,use_threads=True)
    last=None
    for s in range(0,BARS,batch):
        b=next(stream)
        assert b.num_rows==batch and not any(x.null_count for x in b.columns)
        def get(k):
            return b.column(b.schema.get_field_index(k)).to_numpy()
        def num(k):
            return pc.cast(b.column(b.schema.get_field_index(k)),pa.float64(),safe=False).to_numpy()
        ts=FIRST_MS+np.arange(s,s+batch,dtype=np.int64)*1000
        assert np.array_equal(get('timestamp_utc'),ts)
        assert np.array_equal(get('close_timestamp_utc'),ts+999)
        assert np.array_equal(get('available_at_utc'),ts+1000)
        price=num('close')
        vol,buy,sell=num('volume_base'),num('taker_buy_base'),num('taker_sell_base')
        assert price.min()>0 and min(vol.min(),buy.min(),sell.min(),get('trade_count').min())>=0
        assert np.allclose(buy+sell,vol,rtol=1e-8,atol=2e-8)
        logp=np.log(price)
        rv=np.diff(logp,prepend=logp[0] if last is None else last)**2
        last=logp[-1]
        end=s+batch
        dest=slice(s//10,end//10)
        bars[0,dest]=price[9::10]
        for j,v in enumerate((vol,buy-sell,get('trade_count'),rv),1):
            bars[j,dest]=v.reshape(-1,10).sum(1)
        if (end//batch)%40==0 or end==BARS:
            print(f'{end:,}/{BARS:,} seconds of market history and labels',flush=True)
    return bars

def derive(bars,i):
    # The last complete bar has index p. Only future labels use later prices.
    p=i*180+179
    close=bars[0]
    windows=(60,300,600,900,1800,3600,21600)
    offsets=np.array(windows)//10
    assert p.min()>=max(offsets) and p.max()+max(H)//10<len(close)
    def roll(v):
        cs=np.cumsum(v,dtype='f8')
        return cs[p,None]-cs[p[:,None]-offsets]
    V,F,N,R=map(roll,bars[1:])
    assert np.isfinite(bars).all() and np.min(N)>=0
    response=np.log(close[p,None]/close[p[:,None]-offsets])
    panel=dict(close=close[p],ret=response,pressure=F/np.maximum(V,1e-8),
               trades=N,rv=np.sqrt(np.maximum(R,0)),volume=V)
    for h in H:
        panel['prev'+str(h)]=np.sign(close[p]-close[p-h//10])
        panel['sign'+str(h)]=np.sign(close[p+h//10]-close[p]).astype('i1')
    return panel

def panel_for(par,a,out):
    path=out/'panel.npz'
    if not valid_cache(path):
        p=derive(aggregate(par),a['anchor'])
        np.testing.assert_allclose(p['close'],a['close'],rtol=0,atol=1.e-8)
        save_cache(path,**p)
    with np.load(path,allow_pickle=False) as f:
        panel={k:f[k] for k in f.files}
    assert all(np.isfinite(z).all() for z in panel.values())
    np.testing.assert_allclose(panel['close'],a['close'],rtol=0,atol=1.e-8)
    return panel

# %% Baseline from experiment 05
def design(a,info,p,h,fit,rows):
    spec=info['config'][str(h)]
    ix=a['anchor'][rows]
    keys=[info['components'].index(k) for k,lag in spec['components']]
    x=a['x'][np.ix_(rows,keys)]
    assert np.array_equal(rows[:len(fit)],fit)
    ref=np.asfortranarray(np.sort(x[:len(fit)],axis=0))
    edges=np.quantile(ref,[1/3,2/3],axis=0,method='inverted_cdf')
    codes=(x>edges[0]).astype('i4')+(x>edges[1]).astype('i4')
    ranks=np.empty_like(x,dtype='f8')
    for j,c in enumerate(ref.T):
        l=c.searchsorted(x[:,j],'left')
        r=c.searchsorted(x[:,j],'right')
        ranks[:,j]=ndtri((l+r+1.)/(2.*(len(c)+1))).clip(-3,3)
    # Encode each joint categorical feature as the base-three index of its terciles.
    names={s:j for j,(s,lag) in enumerate(spec['components']) if lag==0}
    cats=[sum(codes[:,names[k]]*3**j for j,k in enumerate(group.split('+'))) for group in spec['groups']]
    z=np.column_stack((a['controls'][rows,H.index(h)],(ix+1)%48,p['prev'+str(h)][rows]))
    mat=np.column_stack((z,ranks,*cats))
    catidx=[1]+list(range(3+len(keys),mat.shape[1]))
    assert np.isfinite(mat).all() and len(keys)==len(names)
    return mat,catidx,ranks

def tree(x,y,fit,pred,cat,rounds=48,**options):
    data=lgb.Dataset(np.ascontiguousarray(x[fit]),label=y[fit],categorical_feature=cat)
    clf=lgb.train({**LGB,**options},data,num_boost_round=rounds)
    return clf.predict(np.ascontiguousarray(x[pred]),num_threads=2)

# %% 1 · Volatility regime specialists
def regimes(p,rows,n):
    v=p['rv'][rows,-1]
    cuts=np.quantile(v[:n],[1/3,2/3])
    assert cuts[0]<cuts[1]
    return np.searchsorted(cuts,v),cuts

def experts(x,y,n,cat,regime,global_prob=None):
    tr=np.arange(n)
    te=np.arange(n,len(x))
    if global_prob is None:
        global_prob=tree(x,y,tr,te,cat)
    prob=global_prob.copy()
    for k in range(3):
        sub=tr[regime[tr]==k]
        where=np.flatnonzero(regime[te]==k)
        assert len(sub)>1000 and len(np.unique(y[sub]))==2
        if len(where):
            local=tree(x,y,sub,te[where],cat)
            prob[where]=(prob[where]+local)/2
    return prob

# %% 2 · Buying pressure and price response
def pressure_features(p):
    # Both pressure and response are dimensionless and bounded between −1 and 1.
    f=p['pressure'][:,:6].clip(-1,1)
    r=np.tanh(p['ret'][:,:6]/np.maximum(p['rv'][:,:6],1e-8))
    opposite=(f*r<0).astype(float)
    buy_absorbed=np.maximum(f,0)*(1-r)
    sell_absorbed=np.maximum(-f,0)*(1+r)
    volume_rate=p['volume'][:,:6]/np.array([60,300,600,900,1800,3600])
    avg_size=p['volume'][:,:6]/np.maximum(p['trades'][:,:6],1)
    x=np.column_stack((f,r,f-r,opposite,f*r,buy_absorbed,sell_absorbed,
                       np.log1p(volume_rate),np.log1p(avg_size)))
    return x,f,r

# %% 3 · Agreement and divergence across time scales
def scales(f,r,ks,info):
    names=info['convergence']['features']
    score=ks[:,[names.index('ks_s_'+str(w)) for w in (600,900,1800,3600,21600,86400)]]
    cols=[ks]
    for x in (f,r,score):
        vote=np.sign(x)
        cols.extend([np.diff(x,axis=1),x[:,0]-x[:,-1],x.std(1),
                     x.mean(1),vote.mean(1),np.abs(vote.mean(1)),
                     (vote[:,1:]*vote[:,:-1]<0).mean(1)])
    cols.extend([(f*r>0).mean(1),(f*r<0).mean(1),np.sign(f).mean(1)*np.sign(r).mean(1),
                 f[:,:3].mean(1)-f[:,3:].mean(1),r[:,:3].mean(1)-r[:,3:].mean(1),
                 f[:,:3].mean(1)*r[:,3:].mean(1),r[:,:3].mean(1)*f[:,3:].mean(1)])
    return np.column_stack(cols)

# %% 4 · Candidate models and ensemble weights from out-of-sample errors
def predict_fold(a,info,p,h,part,extra,multi):
    i=a['anchor']
    sign=p['sign'+str(h)]
    fit=np.flatnonzero((i<=part[0]-GAP)&(sign!=0))
    use=np.flatnonzero((i>=part[0])&(i<=part[-1]))
    rows=np.r_[fit,use]
    n=len(fit)
    assert np.array_equal(i[use],part) and (part[0]-i[fit[-1]])*1800-h>=86400
    # The last confirmation anchor from the feature screen was 34083.
    assert 34083<=part[0]-GAP
    y=(sign[fit]>0).astype('f8')
    tr=np.arange(n)
    te=np.arange(n,len(rows))
    x,cat,ranks=design(a,info,p,h,fit,rows)
    reg,cuts=regimes(p,rows,n)
    x2=np.column_stack((x,extra[rows]))
    x3=np.column_stack((x2,multi[rows]))
    assert np.isfinite(x3).all()
    p0=tree(x,y,tr,te,cat)
    p1=experts(x,y,n,cat,reg,p0)
    p2=experts(x2,y,n,cat,reg)
    p3=experts(x3,y,n,cat,reg)
    # Logistic regression uses continuous variables and a cyclical time-of-day encoding.
    hour=x[:,1]*np.pi/24
    alt=np.column_stack((x[:,0],np.sin(hour),np.cos(hour),x[:,2],ranks,extra[rows],multi[rows]))
    z=StandardScaler().fit(alt[tr]).transform(alt).clip(-5,5)
    clf=LogisticRegression(C=.001,max_iter=500,tol=1.e-7,random_state=SEED)
    p4=clf.fit(z[tr],y).predict_proba(z[te])[:,1]
    flow=np.column_stack((x[:,:3],extra[rows],multi[rows,-7:]))
    p5=tree(flow,y,tr,te,[1],rounds=36,max_depth=2,num_leaves=4,min_data_in_leaf=260)
    probs=np.column_stack((p0,p1,p2,p3,p4,p5))
    assert np.isfinite(probs).all() and np.all((probs>0)&(probs<1))
    return dict(i=part,probs=probs,reg=reg[te],cuts=cuts,n=n,train_end=i[fit[-1]])

def losses(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def mix(y,p):
    err=((p>=.5)!=y[:,None]).astype('f8')
    err-=err.mean(0)
    z=err/np.maximum(np.linalg.norm(err,axis=0),1e-12)
    rho=(z.T@z).clip(-1,1)
    loss=losses(y[:,None],p).mean(0)
    keep=[]
    for j in np.argsort(loss,kind='stable'):
        if not keep or max(rho[j,keep])<.85:
            keep.append(int(j))
    w=np.zeros(len(loss))
    # Assign higher weights to candidates with lower loss and fewer shared errors.
    R=np.maximum(rho[np.ix_(keep,keep)],0)
    np.fill_diagonal(R,0)
    w[keep]=softmax(-loss[keep]/.005)/(1+R.sum(1))
    w/=w.sum()
    return w,rho,loss

# %% 5 · Adaptive threshold calibration
def f1_from_counts(counts):
    tn,fp,fn,tp=np.moveaxis(counts,-1,0)
    return tn/np.maximum(2*tn+fp+fn,1)+tp/np.maximum(2*tp+fp+fn,1)

def threshold(y,p):
    # Candidate cutoffs range from 0.440 to 0.560 in 0.005 steps.
    grid=np.arange(88,113)/200
    pred=p[:,None]>=grid
    up=y[:,None]==1
    c=np.stack([(~pred&~up).sum(0),(pred&~up).sum(0),(~pred&up).sum(0),(pred&up).sum(0)],axis=1)
    value=f1_from_counts(c)-8*(grid-.5)**2
    return grid[np.lexsort((grid,np.abs(grid-.5),-value))[0]]

def adapt(ix,sign,probs,h):
    score=np.full((len(ix),6),np.nan)
    score[:,:4]=probs[:,:4]
    limit=np.full(len(ix),.5)
    audit=[]
    # Refit the weights and threshold on disjoint windows each week and at block starts.
    for b,part in enumerate(FOLDS[1:],2):
        for origin in part[::336]:
            stop=min(origin+336,part[-1]+1)
            last=origin-GAP
            start_threshold=last-671
            first=max(EV,last-2687)
            old=(ix>=first)&(ix<=start_threshold-GAP)&(sign!=0)
            recent=(ix>=start_threshold)&(ix<=last)&(sign!=0)
            target=(ix>=origin)&(ix<stop)
            assert old.sum()>700 and recent.sum()>600
            assert (ix[recent].min()-ix[old].max())*1800-h>=86400
            assert (origin-ix[recent].max())*1800-h>=86400
            w,rho,ll=mix(sign[old]>0,probs[old])
            cut=threshold(sign[recent]>0,probs[recent]@w)
            score[target,4]=(probs[target]@w)
            score[target,5]=score[target,4]
            limit[target]=cut
            audit.append(dict(h=h,block=b,origin=origin,through=stop-1,
                weights_start=ix[old].min(),weights_end=ix[old].max(),n_weights=old.sum(),
                threshold_start=ix[recent].min(),threshold_end=ix[recent].max(),n_threshold=recent.sum(),
                threshold=cut,active_models=(w>0).sum(),**{'weight_'+k:v for k,v in zip(POOL,w)},
                correlations=json.dumps(rho.round(6).tolist()),losses=json.dumps(ll.tolist())))
    assert np.isfinite(score[ix>=START]).all()
    return score,limit,audit

# %% Expanding walk-forward windows and checkpoints
def walk(a,info,p,cache):
    extra,f,r=pressure_features(p)
    multi=scales(f,r,a['ks'].astype('f8'),info)
    frames,folds,updates=[],[],[]
    for h in H:
        pieces=[]
        for b,part in enumerate(FOLDS,1):
            path=cache/f'h{h}_b{b}.npz'
            if not valid_cache(path):
                with threadpool_limits(limits=2):
                    data=predict_fold(a,info,p,h,part,extra,multi)
                save_cache(path,**data)
                action='trained'
            else:
                action='restored'
            with np.load(path,allow_pickle=False) as loaded:
                u={k:loaded[k] for k in loaded.files}
            assert np.array_equal(u['i'],part)
            gap=(part[0]-int(u['train_end']))*1800-h
            assert gap>=86400
            folds.append(dict(h=h,block=b,role='calibration' if b==1 else 'evaluation',
                fit_start=T,fit_end=int(u['train_end']),n_fit=int(u['n']),embargo_s=gap,
                start=part[0],end=part[-1],start_utc=clock(part[0]),end_utc=clock(part[-1]),
                tercile_1=u['cuts'][0],tercile_2=u['cuts'][1],
                **{f'n_regime_{k}':int((u['reg']==k).sum()) for k in range(3)}))
            pieces.append(u)
            print(f'{h//60} min | block {b} of 4 | {action} | {int(u["n"]):,} training examples',flush=True)
        ix=np.concatenate([q['i'] for q in pieces])
        probs=np.vstack([q['probs'] for q in pieces])
        reg=np.concatenate([q['reg'] for q in pieces])
        assert np.array_equal(ix,np.arange(EV,END))
        sign=p['sign'+str(h)][ix-T]
        score,cut,rows=adapt(ix,sign,probs,h)
        updates.extend(rows)
        blk=np.concatenate([np.full(len(part),j+1) for j,part in enumerate(FOLDS)])
        frame=pd.DataFrame(dict(h=h,anchor=ix,utc=clock(ix),block=blk,sign=sign,regime=reg,
            scored=(ix>=START)&(sign!=0),threshold=np.where(ix>=START,cut,np.nan),
            logit=probs[:,4],flow=probs[:,5],**{f'p{j}':score[:,j] for j in range(6)}))
        frames.append(frame)
    return pd.concat(frames,ignore_index=True),pd.DataFrame(folds),pd.DataFrame(updates)

# %% Evaluation by forecast horizon
def metrics(y,cls,prob):
    counts=np.bincount(2*y.astype(int)+cls.astype(int),minlength=4)
    tn,fp,fn,tp=map(int,counts)
    rec0,rec1=tn/(tn+fp),tp/(tp+fn)
    f0,f1=2*tn/(2*tn+fp+fn),2*tp/(2*tp+fp+fn)
    vals=[(f0+f1)/2,(rec0+rec1)/2,rec0,rec1,losses(y,prob).mean()]
    check=[f1_score(y,cls,average='macro'),balanced_accuracy_score(y,cls),
           *recall_score(y,cls,labels=[0,1],average=None),log_loss(y,prob)]
    np.testing.assert_allclose(vals,check,atol=1e-12,rtol=1e-12)
    return dict(n=len(y),macro_f1=vals[0],balanced_accuracy=vals[1],recall_macro=vals[1],
                recall_down=rec0,recall_up=rec1,recall_min=min(rec0,rec1),f1_down=f0,f1_up=f1,
                logloss=vals[4],tn=tn,fp=fp,fn=fn,tp=tp)

def dm(ix,improvement):
    # Bartlett HAC with 48 lags. A positive statistic favors the candidate.
    v=np.zeros(END-START)
    v[ix-START]=improvement-improvement.mean()
    var=v@v+2*sum((1-k/49)*(v[:-k]@v[k:]) for k in range(1,49))
    t=improvement.sum()/np.sqrt(max(var,1.e-20))
    return t,norm.sf(t)

def interval(x):
    return np.quantile(x,[.025,.975])

def assess(pred):
    from scipy.stats import false_discovery_control
    result,blocks=[],[]
    for h in H:
        all_rows=pred[(pred.h==h)&(pred.block>1)]
        valid=all_rows[all_rows.scored]
        ix=valid.anchor.to_numpy()
        y=(valid.sign.to_numpy()>0).astype(int)
        assert np.array_equal(all_rows.anchor,np.arange(START,END))
        assert np.array_equal(valid.anchor,all_rows[all_rows.sign!=0].anchor)
        # Preserve clock gaps from flat returns and reuse the same daily draws across steps.
        bid=(ix-START)//48
        nb=(END-START+47)//48
        rng=np.random.default_rng(SEED+h)
        weights=rng.multinomial(nb,np.full(nb,1/nb),size=5000)
        sample=[]
        stats=[]
        for j,name in enumerate(METHODS):
            prob=valid['p'+str(j)].to_numpy()
            cls=prob>=(valid.threshold.to_numpy() if j==5 else .5)
            assert np.isfinite(prob).all() and np.isin(y,[0,1]).all()
            m=metrics(y,cls,prob)
            stats.append(m)
            c=np.bincount(4*bid+2*y+cls,minlength=nb*4).reshape(nb,4)
            boot=f1_from_counts(weights@c)
            sample.append(boot)
            low,high=interval(boot)
            dlow,dhigh=interval(boot-sample[0])
            last=max(0,j-1)
            plow,phigh=interval(boot-sample[last])
            gain=losses(y,valid.p0.to_numpy())-losses(y,prob)
            t,pr=dm(ix,gain) if j else (np.nan,np.nan)
            result.append(dict(h=h,step=j,method=name,anchors=len(all_rows),
                flats=len(all_rows)-len(valid),nonflat_coverage=len(valid)/(all_rows.sign!=0).sum(),
                **m,ci95_low=low,ci95_high=high,delta_f1=m['macro_f1']-stats[0]['macro_f1'],
                delta_low=dlow,delta_high=dhigh,vs_previous=m['macro_f1']-stats[last]['macro_f1'],
                previous_low=plow,previous_high=phigh,logloss_gain=gain.mean(),DM=t,p_DM=pr))
            for b in (2,3,4):
                mask=valid.block.to_numpy()==b
                blocks.append(dict(h=h,step=j,method=name,block=b,flats=(all_rows.block==b).sum()-mask.sum(),
                    **metrics(y[mask],cls[mask],prob[mask])))
    res=pd.DataFrame(result)
    # Step 5 changes decisions only. Its probabilities and log loss match step 4.
    unique=res.step.isin((1,2,3,4))
    res.loc[unique,'q_DM']=false_discovery_control(res.loc[unique,'p_DM'].to_numpy(),method='bh')
    res.loc[res.step==5,'q_DM']=res.loc[res.step==4,'q_DM'].to_numpy()
    assert res.shape[0]==18 and len(blocks)==54
    return res,pd.DataFrame(blocks)

# %% Temporal integrity checks
def audit_time(pred,folds,updates):
    assert len(folds)==12 and (folds.embargo_s>=86400).all()
    assert ((updates.threshold_start-updates.weights_end)*1800-updates.h>=86400).all()
    assert ((updates.origin-updates.threshold_end)*1800-updates.h>=86400).all()
    assert (updates.active_models>=1).all()
    np.testing.assert_allclose(updates.filter(regex='^weight_').sum(axis=1),1)
    for h in H:
        g=pred[pred.h==h]
        ix=g.anchor.to_numpy()
        pool=g[['p0','p1','p2','p3','logit','flow']].to_numpy()
        signs=g.sign.to_numpy()
        assert np.array_equal(ix,np.arange(EV,END))
        # Reversing labels from the embargo onward must leave the current forecast unchanged.
        for part in FOLDS[1:]:
            pos=part[0]
            changed=signs.copy()
            changed[ix>pos-GAP]*=-1
            new,thresholds,_=adapt(ix,changed,pool,h)
            mask=(ix>=START)&(ix<pos+336)
            np.testing.assert_allclose(new[mask,4],g.p4.to_numpy()[mask],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(thresholds[mask],g.threshold.to_numpy()[mask])
        assert np.array_equal(g.p4[g.scored],g.p5[g.scored])
    # Changing future prices can change labels. Past features must stay fixed.
    rng=np.random.default_rng(SEED)
    small=np.abs(rng.normal(size=(5,22*180)))+.1
    small[0]+=40000
    i=np.arange(13,21)
    before=derive(small,i)
    small[:,(i[-1]+1)*180:]*=2
    after=derive(small,i)
    for k in before:
        if not k.startswith('sign'):
            np.testing.assert_array_equal(before[k],after[k])

def print_table(res):
    print('Macro F1 (%) on the same three evaluation blocks')
    table=res.pivot(index='step',columns='h',values='macro_f1')*100
    table.index=METHODS
    table.columns=['10 min','15 min','30 min']
    print(table.round(3).to_string())
    print('Final step (%)')
    keys=['macro_f1','balanced_accuracy','recall_down','recall_up','delta_f1']
    print((res[res.step==5].set_index('h')[keys]*100).round(3).to_string())
    print('delta_f1 is the change from the baseline in percentage points. Acceptance levels remain undefined.')

def execute(raw,pack,output,code_hash):
    versions={k:metadata.version(k) for k in ('numpy','pandas','scipy','pyarrow','scikit-learn','threadpoolctl','lightgbm')}
    key=hashlib.sha256((RAW_SHA+PACK_SHA+code_hash+str(versions)+sys.version).encode()).hexdigest()[:16]
    cache=output/'checkpoint'/key
    result=output/'results'/key
    cache.mkdir(exist_ok=True,parents=True)
    result.mkdir(exist_ok=True,parents=True)
    par,a,info=inputs(raw,pack)
    p=panel_for(par,a,cache)
    pred,folds,updates=walk(a,info,p,cache)
    audit_time(pred,folds,updates)
    res,blocks=assess(pred)
    for file,df in [('metrics',res),('blocks',blocks),('splits',folds),('adaptation',updates)]:
        df.to_csv(result/(file+'.csv'),index=False,encoding='utf-8-sig')
    pred.to_parquet(result/'predictions.parquet',index=False,compression='zstd')
    write_json(result/'provenance.json',info)
    files=['metrics.csv','blocks.csv','splits.csv','adaptation.csv','predictions.parquet','provenance.json']
    write_json(result/'run.json',dict(id=key,python=sys.version,packages=versions,seed=SEED,
        engine_sha256=code_hash,source=NAME,sha256=RAW_SHA,
        inputs_sha256=PACK_SHA,source_rows=par.metadata.num_rows,market_rows=BARS,
        prefix_end_utc_inclusive=clock(END),evaluation_start_utc=clock(START),evaluation_end_utc=clock(END-1),
        classes=['down','up'],levels=None,reserved_splits_opened=[],steps=METHODS,
        checks=['timestamps','05 close prices','label maturity and embargo','invariance to future data','scikit-learn metrics','ensemble weights'],
        files={name:sha(result/name) for name in files}))
    print_table(res)
    print('Results saved to',result)
    return result

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    raw=Path(os.getenv('BTC_PARQUET',str(Path.home()/'Downloads'/NAME)))
    pack=Path(os.getenv('E5_PACK',str(here/'E5_inputs.npz')))
    output=Path(os.getenv('E5_OUT',str(here/'output')))
    execute(raw,pack,output,hashlib.sha256(Path(__file__).read_text(encoding='utf8').encode()).hexdigest())
