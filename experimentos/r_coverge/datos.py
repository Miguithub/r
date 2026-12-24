from pathlib import Path
import json, os, hashlib
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
import pandas as pd

BASE=Path(__file__).resolve().parent
CACHE=BASE/'cache'
CACHE.mkdir(exist_ok=True)
ID='1HrM7Q7QMCcF8gYFuhNdkr583a9ABoubd'
MD5='02236db2a4c9763db2c59a1278e1040b'
NAME='BTCUSDT-1s-merged-2023-04-to-2026-10.parquet'
def check():
    f=Path(os.environ.get('BTC_PARQUET', Path.home()/'Downloads'/NAME))
    if not f.exists():
        import gdown
        f=CACHE/NAME
        if not f.exists(): gdown.download(id=ID,output=str(f),quiet=False)
    with f.open('rb') as b:
        digest=hashlib.file_digest(b,'md5').hexdigest()
    if digest!=MD5: raise ValueError(f'Base no autorizada {digest}')
    return f
def dump(p,o):
    Path(p).write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def main():
    f=check()
    p=pq.ParquetFile(f)
    n=p.metadata.num_rows
    assert n%1800==0
    null=dict.fromkeys(p.schema.names,0)
    start=None
    m=0
    ret=np.lib.format.open_memmap(CACHE/'r.npy',mode='w+',dtype='float32',shape=(n//1800,1800))
    feats=[]
    for batch in p.iter_batches(batch_size=1800*200):
        for k in null: null[k]+=batch.column(k).null_count
        def a(k):
            return pc.cast(batch.column(k),'float64',safe=False).to_numpy().reshape(-1,1800)
        ts=batch.column('timestamp_utc').to_numpy()
        if start is None: start=int(ts[0])
        assert np.all(ts==start+np.arange(m,m+len(ts))*1000)
        assert np.all(batch.column('available_at_utc').to_numpy()==ts+1000)
        assert np.all(batch.column('close_timestamp_utc').to_numpy()==ts+999)
        c=a('close')
        if m==0: last=a('open')[0,0]
        assert np.all(c>0)
        r=np.diff(np.log(c.ravel()),prepend=np.log(last)).reshape(c.shape)
        last=c[-1,-1]
        ret[m//1800:(m+len(ts))//1800]=r
        d={'t':ts[1799::1800]+1000,'p':c[:,-1]}
        for h in (10,15,30): d['future'+str(h)]=c[:,h*60-1]
        high,low=a('high'),a('low')
        vol,quote,trades,buy,sell,bq,sq=[a(k) for k in ('volume_base','volume_quote','trade_count','taker_buy_base','taker_sell_base','taker_buy_quote','taker_sell_quote')]
        o=a('open')
        for h in [1,10,30]:
            s=slice(-60*h,None)
            z=r[:,s]
            def tot(x): return x[:,s].sum(1)
            v=tot(vol)
            q=tot(quote)
            u=z-z.mean(1,keepdims=True)
            var=(u*u).mean(1)
            w=u/np.maximum(np.sqrt(var[:,None]),1e-12)
            data=dict(ret=z.sum(1),var=var,skew=(w**3).mean(1),kurt=(w**4).mean(1)-3,rv=np.sqrt((z*z).sum(1)),rng=np.log(high[:,s].max(1)/low[:,s].min(1)),body=np.log(c[:,-1]/o[:,-h*60]),vol=np.log1p(v),quote=np.log1p(q),trades=np.log1p(tot(trades)),flow=(tot(buy)-tot(sell))/np.maximum(v,1e-12),qflow=(tot(bq)-tot(sq))/np.maximum(q,1e-12),vwap=np.where(v>0,q/np.maximum(v,1e-12)/c[:,-1]-1,0),active=(trades[:,s]>0).mean(1))
            d.update({k+str(h):x for k,x in data.items()})
        for k,x in [('rr',r),('vv',vol),('ff',buy-sell),('rvv',r*r)]:
            sub=x.reshape(len(c),30,60).sum(-1)
            for j in range(30): d[k+'_'+str(j)]=sub[:,j]
        feats.append(pd.DataFrame(d))
        m+=len(ts)
        if m%7200000==0: print(m,flush=True)
    assert m==n and not sum(null.values()),null
    ret.flush()
    e=pd.concat(feats,ignore_index=True)
    for h in [10,15,30]:
        e['y'+str(h)]=np.log(e.pop('future'+str(h)).shift(-1)/e.p)
    e.to_parquet(CACHE/'bloques.parquet',index=False)
    fmt=lambda t: pd.Timestamp(t,unit='ms',tz='UTC').isoformat()
    dump(BASE/'00_dataset_check.json',dict(file_id=ID,url='https://drive.google.com/file/d/'+ID+'/view',nombre=f.name,md5=MD5,bytes=f.stat().st_size,filas=n,columnas=len(null),faltantes=null,inicio_utc=fmt(start),fin_utc=fmt(int(ts[-1])),ultimo_disponible_utc=fmt(int(ts[-1])+1000),frecuencia_ms=1000,huecos=0,duplicados=0,anclas_30min=len(e),tipos={col.name:str(col.type) for col in p.schema_arrow}))
    print('Base completa',e.shape,flush=True)
if __name__=='__main__': main()
