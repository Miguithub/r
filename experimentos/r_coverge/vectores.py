from datos import *
import ks
from itertools import product

H=(10,15,30)
TASK=[(h,c,f'{h}_{c}') for h,c in product(H,[2,3])]
def yclass(y,c):
    return np.where(y==0,-1,(y>0).astype(int)) if c==2 else (y>.002).astype(int)+(y>=-.002).astype(int)
def parts(n):
    a,b,c=[int(n*x) for x in (.65,.80,.95)]
    return {'train':np.arange(336,a-2),'val':np.arange(a,b-2),'test':np.arange(b,c-2),'wf':np.arange(c,n-1)}
def build():
    check()
    df=pd.read_parquet(CACHE/'bloques.parquet')
    n=len(df)
    if not (CACHE/'ks.npz').exists(): np.savez(CACHE/'ks.npz',**ks.build(np.load(CACHE/'r.npy',mmap_mode='r')))
    K=np.load(CACHE/'ks.npz')
    x={}
    specs=[]
    def add(code,u,win,description,options='ez'):
        x[code]=np.asarray(u,dtype=np.float32).reshape(n,-1)
        assert np.isfinite(x[code][336:]).all(),code
        for pair in options.split():
            dist,scale=[{'e':'euclidea','c':'coseno','m':'mahalanobis'}[pair[0]],{'z':'z','r':'robusto','n':'ninguno'}[pair[1]]]
            specs.append(dict(kernel=code+'-'+pair,vector=code,ventana=str(win),variables=description,dimension=x[code].shape[1],distancia=dist,escalado=scale))
    def seq(code,k): return df[[code+'_'+str(l) for l in range(30-k,30)]].to_numpy()
    def cols(lst,h):return df[[key+str(h) for key in lst.split()]].to_numpy()
    for h in [1,10,30]:
        s=str(h)
        r=cols('ret',h)
        v=cols('rv',h)
        m=cols('var skew kurt',h)
        z=np.arcsinh(1000*r)
        scaled=r/np.maximum(v,1e-10)
        add('asinh'+s,z,h,'asinh de 1000 veces el retorno','en')
        add('volret'+s,scaled,h,'retorno dividido por volatilidad realizada','en')
        add('mom'+s,np.c_[z,m],h,'retorno asinh, varianza, asimetría y exceso de curtosis','ez er cz mz')
        add('asim'+s,m[:,1],h,'asimetría','en')
        add('cola'+s,m[:,2],h,'exceso de curtosis','en')
        add('var'+s,m[:,0],h,'varianza de retornos por segundo','en')
        add('rv'+s,v,h,'volatilidad realizada','en')
        add('rango'+s,cols('rng body',h),h,'rango máximo-mínimo y cuerpo de la vela','ez')
        add('volumen'+s,cols('vol quote trades active',h),h,'log de volumen base, cotizado y operaciones, fracción de segundos activos','er ez')
        add('flujo'+s,cols('flow qflow vwap',h),h,'desequilibrio taker en base y cotizada, VWAP frente al cierre','er ez')
        add('orden'+s,cols('flow',h),h,'desequilibrio taker en moneda base','en')
        a=K['ks'+s]
        for j,ref in enumerate(('N','H','D')):
            add('ks'+ref+s,a[:,6*j:6*j+6],h,'KS con signo por tercil, referencia '+ref,'en ez')
            add('sin'+ref+s,np.delete(a,np.s_[6*j:6*j+6],axis=1),h,'KS omitiendo referencia '+ref,'ez')
        add('ksAbs'+s,a.reshape(n,9,2).max(2),h,'KS sin signo, tres referencias','ez')
        add('ks'+s,a,h,'18 KS con signo frente a normal, historia y día','ez cn er mz')
        add('foto'+s,np.c_[z,m,v,a],h,'momentos, RV y KS','ez cz')
        for desc,sub in [('sinKS',np.c_[z,m,v]),('sinMom',np.c_[v,a]),('sinRV',np.c_[z,m,a])]:
            add(desc+s,sub,h,'ablación '+desc,'ez')
    for j in [10,30]:
        for k,descr in [('rr','retornos'),('rvv','varianza realizada'),('vv','volumen'),('ff','flujo neto')]:
            u=seq(k,j)
            if k=='rvv':u=np.sqrt(u)
            add(k+'seq'+str(j),u,j,descr+' por minuto','ez cn')
    angle=2*np.pi*(df.t.to_numpy()%86400000)/86400000
    add('hora',np.c_[np.sin(angle),np.cos(angle)],'UTC','fase intradía','en')
    daily=df.rv30.rolling(48).mean()
    add('dia',np.c_[df.ret30.rolling(48).sum(),daily,df.vol30.rolling(48).mean(),df.rv30/daily],1440,'retorno, RV media, volumen medio y RV relativa','ez er')
    mins=seq('rvv',30)**.5
    waves=np.lib.stride_tricks.sliding_window_view(mins.reshape(-1),360)[::30]
    f=np.abs(np.fft.rfft(waves,axis=1))**2
    bands=[np.log1p(1e6*f[:,i:j].sum(1)) for i,j in [(0,1),(1,4),(4,13),(13,61),(61,181)]]
    add('fourier',np.pad(np.array(bands).T,((11,0),(0,0))),360,'potencia de RV por minuto, DC y cuatro bandas','ez er cz')
    for key in ['ret','skew','kurt','rv','vol','flow']:
        add(key+'Multi',df[[key+str(h) for h in [1,10,30]]],'1/10/30',key+' en tres escalas','ez er')
    add('fotoMulti',np.hstack([x['foto'+str(h)] for h in [1,10,30]]),'1/10/30','tres escalas con momentos, RV y KS','ez cz mz')
    add('lags',np.column_stack([df.ret30.shift(j) for j in range(6)]+[df.ret30.diff(),df.ret30.rolling(6).std()]),180,'retornos rezagados, diferencia y desvío','ez')
    np.savez(CACHE/'X.npz',**x)
    pd.DataFrame(specs).to_csv(BASE/'01_kernels.csv',index=False)
    rows=[]
    for split,ix in parts(n).items():
        for h,c,key in TASK:
            y=yclass(df['y'+str(h)].to_numpy()[ix],c)
            labels=['baja','sube'] if c==2 else ['baja','neutral','sube']
            rows.append(dict(split=split,h=h,clases=c,desde=pd.Timestamp(df.t[ix[0]],unit='ms',tz='UTC'),hasta=pd.Timestamp(df.t[ix[-1]],unit='ms',tz='UTC'),anclas=len(ix),excluidos=int((y==-1).sum()),**{k:int((y==i).sum()) for i,k in enumerate(labels)}))
    pd.DataFrame(rows).to_csv(BASE/'00_clases.csv',index=False)
    print('Kernels',len(specs),flush=True)
if __name__=='__main__':build()
