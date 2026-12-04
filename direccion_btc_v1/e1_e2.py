# E1 and E2 source exported from Colab. Saved cell outputs are excluded.

# %%
# PANEL ÚNICO: controles de ejecución y selección experimental.
# False excluye del contador y de la corrida. Hiperparámetros: secciones de cada modelo.
RUN = dict(prepare=True, experiment1=True, experiment2=True, final_holdouts=True)
NEW_RANDOM_SEEDS = False
RESUME_CAMPAIGN = ''
SEEDS = [42, 137]

CLASS_ENABLED = {2: False, 3: True}  # Binaria APAGADA; ternaria ENCENDIDA.
HORIZON_ENABLED = {10: True, 15: True, 30: True}  # Minutos.
FAMILY_ENABLED = {'5s': True, '10s': False, '30s': False, '1min': False, '5min': True}
SIZE_ENABLED = {86400: False, 259200: False, 432000: True, 3888000: True, 15552000: True}

BASELINE_ENABLED = dict(majority=True, persistence=True, logit=True, xgb=True)
E1_ENABLED = dict(rzm=True, rfilm=True, zm=True, gate=True)
AXIS_ENABLED = {'A': True, 'B': True, 'C': True, 'D': True, 'E': True, 'F': True, 'G': True}
E2_MODEL_ENABLED = {
    'REF': True, 'A_lin': True, 'A_pcos': True,
    'G_cew': True, 'G_foc': True, 'G_ord': True, 'G_ls': True,
    'E_ks0': True, 'E_ksabs': True, 'E_ks-noN': True, 'E_ks-noH': True, 'E_ks-noD': True,
    'B_shr': True, 'C_cat': True, 'D_c0': True, 'D_ch0': True, 'D_cfilm': True,
    'F_nomom': True, 'F_nodist': True, 'F_novol': True,
}
ENSEMBLE_ENABLED = dict(soft_voting=True, stacking=True, embeddings_xgb=True)

# %%
# Colab setup: %pip install -q "duckdb>=1.4,<3" "pyarrow>=18,<25" "scipy>=1.13" "pandas>=2.2" "scikit-learn>=1.5" "PyWavelets>=1.6" "xgboost==3.1.2" "filelock>=3.16,<4"

# %%
from pathlib import Path
import os, json, math, hashlib, shutil, random, gc, time, copy
import numpy as np
import pandas as pd
import duckdb, pyarrow as pa, pyarrow.parquet as pq
from scipy.special import ndtr
from scipy.signal import lfilter
from scipy.stats import norm
import pywt
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, log_loss, recall_score
import xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# %%
NOTEBOOK_ID = '17FkqwPNAk0K9C1P0rBCJADt4vA-oPAYX'
FOLDER_ID = '1Bhxm5xM8DzJgOoMI5xRAtSzcMCEhZFB-'
SOURCE_ID = '1HrM7Q7QMCcF8gYFuhNdkr583a9ABoubd'
SOURCE_NAME = 'BTCUSDT-1s-merged-2023-04-to-2026-10.parquet'
SOURCE_SHA256 = 'b7a6a9c94c1a2a87a98a1db58e10e3b1c929e8f7057b6e21d7e9b9f7f5823be7'
ROOT = Path('/content/drive/MyDrive/Neural/BTC/r/Ablacion r_z_m y Experimento 2')
SOURCE_DRIVE = Path('/content/drive/MyDrive/Neural/BTC/BTC_1s') / SOURCE_NAME
WORK = Path('/content/e1e2_multiescala')
VERSION = 'e1e2-multiescala-1'

# %%
PARTITION_SEED = 20261204
FAMILIES = {'5s':5, '10s':10, '30s':30, '1min':60, '5min':300}
HORIZONS = [10, 15, 30]
CLASSES = [2, 3]
# Switches independientes: False excluye la combinación del plan y de la ejecución.

# %%
SIZES = [
    dict(name='convergencia', n=86400, partitions=15, e1=True, e2=False),
    dict(name='ojito', n=259200, partitions=9, e1=True, e2=False),
    dict(name='ojito_v2', n=432000, partitions=6, e1=True, e2=False),
    dict(name='lp', n=3888000, partitions=3, e1=True, e2=True),
    dict(name='muy_lp', n=180*86400, partitions=2, e1=False, e2=True),
]

# %%
DATA = dict(timestamp_unit='ms', threads=2, memory_limit='3GB', arrow_batch=65536,
            max_temp='12GB', minimum_free_gb=12, verify_source_sha256=True)
SPLITS = dict(train=.65, val=.15, test=.15, wf=.05, folds=2,
              development_initial_fraction=.60, embargo_horizons=1)

# %%
FEATURE = dict(history_seconds=7*86400, daily_seconds=86400, fourier_seconds=21600,
    fourier_refresh_seconds=300, reference_sample=2048, ks_grid=65,
    sequence_lengths=[1,10,4], scale_seconds=[60,60,1800], checkpoint_origins=1000, wavelet='db4',
    wavelet_levels=3, c_floor=1e-8, optional_flows=True)

# %%
TARGET = dict(neutral_log_bps=20., binary_zero='drop', probability_threshold=.5)

# %%
TRAIN = dict(batch_size=128, epochs=30, patience=5, lr=3e-4, weight_decay=1e-4,
    clip_norm=1., amp=True, min_delta=1e-5, require_gpu=True, max_flat_gb=1.,
    proto_support_per_class=128, proto_batch_per_class=16)

# %%
E1_MODELS = {}

# %%
E1_MODELS['rzm'] = {'representation': 'rzm', 'hidden': 64, 'layers': 2, 'dropout': 0.15}
E1_MODELS['rzm']["training"] = dict(TRAIN)

# %%
E1_MODELS['rfilm'] = {'representation': 'rfilm', 'hidden': 64, 'layers': 2, 'dropout': 0.15}
E1_MODELS['rfilm']["training"] = dict(TRAIN)

# %%
E1_MODELS['zm'] = {'representation': 'zm', 'hidden': 64, 'layers': 2, 'dropout': 0.15}
E1_MODELS['zm']["training"] = dict(TRAIN)

# %%
E1_MODELS['gate'] = {'representation': 'gate', 'hidden': 64, 'layers': 2, 'dropout': 0.15}
E1_MODELS['gate']["training"] = dict(TRAIN)

# %%
E2_REF = dict(encoder='ms', fusion='att', context='cboth', ks='kssgn',
    family_drop='all', head='peuc', loss='ce', hidden=64, layers=2,
    dropout=.15, attention_heads=4, representation='zm')

# %%
E2_AXES = {
    'A': ('head', ['lin','peuc','pcos']),
    'G': ('loss', ['ce','cew','foc','ord','ls']),
    'E': ('ks', ['ks0','ksabs','kssgn','ks-noN','ks-noH','ks-noD']),
    'B': ('encoder', ['shr','ms']),
    'C': ('fusion', ['cat','att']),
    'D': ('context', ['c0','ch0','cfilm','cboth']),
    'F': ('family_drop', ['all','nomom','nodist','novol']),
}

# %%
LOSS_CFG = dict(focal_gamma=2., label_smoothing=.05, ordinal_weight=1.)

# %%
LOGIT_CFG = dict(C=1., max_iter=1000)

# %%
XGB_CFG = dict(n_estimators=300, max_depth=4, learning_rate=.04,
    subsample=.85, colsample_bytree=.85, reg_lambda=2., max_bin=128,
    early_stopping_rounds=25, tree_method='hist', device='cuda', n_jobs=2)

# %%
ENSEMBLE_CFG = dict(oof_folds=2, top_k=2)  # Activación de ensambles: panel único.

# %%
OUTPUT_CFG = dict(master_format='parquet', flush_every=25, flush_seconds=60)

# %%
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()[:16]

def quote(x): return "'"+str(x).replace("'","''")+"'"

def atomic_csv(path, frame):
    path=Path(path); tmp=path.with_suffix('.tmp.csv')
    frame.to_csv(tmp,index=False); os.replace(tmp,path)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def open_db():
    WORK.mkdir(parents=True,exist_ok=True); (WORK/'spill').mkdir(exist_ok=True)
    db=duckdb.connect()
    for k,v in [('threads',DATA['threads']),('memory_limit',DATA['memory_limit']),
                ('temp_directory',str(WORK/'spill')),('max_temp_directory_size',DATA['max_temp'])]:
        db.execute(f'SET {k} = {quote(v)}')
    db.execute('SET preserve_insertion_order=false')
    return db

def config_signature():
    return digest([VERSION,SOURCE_SHA256,SIZES,FAMILIES,HORIZONS,CLASSES,SEEDS,
        PARTITION_SEED,SPLITS,FEATURE,TARGET,TRAIN,E1_MODELS,E2_REF,E2_AXES,
        LOSS_CFG,LOGIT_CFG,XGB_CFG,ENSEMBLE_CFG,globals().get('MODEL_OVERRIDES',{}),BASELINE_ENABLED,FAMILY_ENABLED,
        HORIZON_ENABLED,CLASS_ENABLED,AXIS_ENABLED,SIZE_ENABLED,E1_ENABLED,E2_MODEL_ENABLED,ENSEMBLE_ENABLED])

# %%
def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()

def atomic_save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp'); torch.save(obj,tmp); os.replace(tmp,path)

def resolve_drive_paths():
    # Resuelve IDs, no depende de que el usuario conserve un nombre de carpeta.
    from google.colab import auth, drive
    from googleapiclient.discovery import build
    import google.auth
    if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
    auth.authenticate_user(); credentials,_=google.auth.default()
    service=build('drive','v3',credentials=credentials,cache_discovery=False)
    def mounted(file_id):
        parts=[]; current=file_id
        root_id=service.files().get(fileId='root',fields='id').execute()['id']
        while current!=root_id:
            meta=service.files().get(fileId=current,fields='id,name,parents').execute()
            parts.append(meta['name']); parents=meta.get('parents',[])
            if not parents: raise ValueError('Archivo fuera de Mi unidad: editar ruta manualmente.')
            current=parents[0]
        return Path('/content/drive/MyDrive').joinpath(*reversed(parts))
    nb=service.files().get(fileId=NOTEBOOK_ID,fields='parents').execute()
    return mounted(nb['parents'][0]),mounted(SOURCE_ID)

def start_campaign():
    global ROOT,SOURCE_DRIVE,OUT,CHECKPOINTS,CAMPAIGN_SEEDS,SIGNATURE
    if 'MASTER_CACHE' in globals():
        if globals().get('MASTER_DIRTY'):flush_masters(force=True)
        MASTER_CACHE.clear();MASTER_DIRTY.clear();MASTER_LAST.clear()
    ROOT,SOURCE_DRIVE=resolve_drive_paths()
    if RESUME_CAMPAIGN:
        OUT=Path(RESUME_CAMPAIGN)
        state=torch.load(OUT/'checkpoints'/'campaign.pt',map_location='cpu',weights_only=False)
        CAMPAIGN_SEEDS=state['seeds']
    elif NEW_RANDOM_SEEDS:
        # Guardar en globals evita crear otra campaña al reejecutar esta celda en la misma sesión.
        if '_NEW_CAMPAIGN' not in globals():
            globals()['_NEW_CAMPAIGN']=(time.strftime('%Y%m%d_%H%M%S')+'_'+os.urandom(3).hex(),
                random.SystemRandom().sample(range(1,2**31-1),len(SEEDS)))
        tag,CAMPAIGN_SEEDS=globals()['_NEW_CAMPAIGN']; OUT=ROOT/('campana_'+tag)
    else: OUT=ROOT; CAMPAIGN_SEEDS=list(SEEDS)
    OUT.mkdir(parents=True,exist_ok=True); WORK.mkdir(parents=True,exist_ok=True)
    SIGNATURE=digest([config_signature(),CAMPAIGN_SEEDS])
    CHECKPOINTS=OUT/'checkpoints'/SIGNATURE; CHECKPOINTS.mkdir(parents=True,exist_ok=True)
    atomic_save(OUT/'checkpoints'/'campaign.pt',dict(seeds=CAMPAIGN_SEEDS,signature=SIGNATURE))
    atomic_save(CHECKPOINTS/'config.pt',dict(signature=SIGNATURE,seeds=CAMPAIGN_SEEDS,
        config={k:globals()[k] for k in ['DATA','FEATURE','SIZES','SPLITS','TRAIN','TARGET',
        'E1_MODELS','E2_REF','E2_AXES','XGB_CFG','LOSS_CFG','ENSEMBLE_CFG',
        'BASELINE_ENABLED','FAMILY_ENABLED','HORIZON_ENABLED','CLASS_ENABLED','AXIS_ENABLED',
        'SIZE_ENABLED','E1_ENABLED','E2_MODEL_ENABLED','ENSEMBLE_ENABLED']},source=SOURCE_ID))
    pa.set_cpu_count(DATA['threads']); pa.set_io_thread_count(DATA['threads'])
    print('Resultados:',OUT,'| semillas:',CAMPAIGN_SEEDS,'| campaña:',SIGNATURE)

def prepare_source():
    # Reanudar desde el motor común evita volver a copiar/leer 5,5 GB de fuente original.
    dest=WORK/('bars5_'+digest([SOURCE_SHA256,DATA['timestamp_unit'],VERSION])+'.parquet')
    persistent=ROOT/'checkpoints'/'common'/dest.name
    if persistent.exists() and not dest.exists():
        shutil.copyfile(persistent,dest.with_suffix('.partial'));os.replace(dest.with_suffix('.partial'),dest)
    if dest.exists():
        db=open_db()
        try:bounds=db.execute(f'SELECT min(t),max(t) FROM read_parquet({quote(dest)})').fetchone()
        finally:db.close()
        return dest,tuple(map(int,bounds))
    if not RUN['prepare']:raise RuntimeError('Falta la preparación común y prepare=False.')
    local=WORK/'source.parquet'; marker=WORK/'source.validated'
    valid=local.exists() and marker.exists() and marker.read_text()==SOURCE_SHA256
    if not valid:
        if not SOURCE_DRIVE.exists(): raise FileNotFoundError(str(SOURCE_DRIVE))
        required=SOURCE_DRIVE.stat().st_size+DATA['minimum_free_gb']*1024**3
        if shutil.disk_usage(WORK).free<required: raise RuntimeError('Espacio local insuficiente para fuente y temporales.')
        tmp=WORK/'source.partial'; shutil.copyfile(SOURCE_DRIVE,tmp)
        if DATA['verify_source_sha256'] and file_sha(tmp)!=SOURCE_SHA256:
            raise ValueError('SHA256 de la fuente distinto del archivo autorizado.')
        os.replace(tmp,local); marker.write_text(SOURCE_SHA256)
    schema=pq.read_schema(local)
    required={'timestamp_utc','close_timestamp_utc','available_at_utc','close','volume_base',
              'taker_buy_base','taker_sell_base'}
    if not required.issubset(schema.names): raise ValueError('Faltan columnas: '+str(required-set(schema.names)))
    if DATA['timestamp_unit'] not in ['s','ms','us','ns']: raise ValueError('Unidad temporal explícita inválida.')
    divisor={'s':1,'ms':1000,'us':1000000,'ns':1000000000}[DATA['timestamp_unit']]
    dest=WORK/('bars5_'+digest([SOURCE_SHA256,DATA['timestamp_unit'],VERSION])+'.parquet')
    persistent=ROOT/'checkpoints'/'common'/dest.name
    if not dest.exists() and persistent.exists():
        shutil.copyfile(persistent,dest.with_suffix('.partial'));os.replace(dest.with_suffix('.partial'),dest)
    if not dest.exists():
        db=open_db()
        try:
            src=f'read_parquet({quote(local)})'
            # Sin read_table: proyección, agregado y escritura directamente en DuckDB.
            db.execute(f'''CREATE VIEW raw AS SELECT
                CAST(timestamp_utc AS BIGINT)//{divisor} AS t,
                CAST(available_at_utc AS DOUBLE)/{divisor} AS available,
                CAST(close_timestamp_utc AS DOUBLE)/{divisor} AS closed,
                CAST(close AS DOUBLE) AS price, CAST(volume_base AS DOUBLE) AS volume,
                CAST(taker_buy_base AS DOUBLE) AS buy, CAST(taker_sell_base AS DOUBLE) AS sell
                FROM {src}''')
            stats=db.execute('SELECT min(t), max(t), count(*), count(DISTINCT t), '
                'count(*) FILTER(WHERE price IS NULL OR NOT isfinite(price) OR price<=0 OR '
                'available IS NULL OR closed IS NULL OR available<closed OR closed<t) FROM raw').fetchone()
            if stats[2]!=stats[3] or stats[4]: raise ValueError('Timestamps duplicados/precios/disponibilidad inválidos: '+str(stats))
            if not 1262304000<=stats[0]<2208988800: raise ValueError('La unidad temporal no produce fechas UTC plausibles.')
            tmp=dest.with_suffix('.partial')
            db.execute(f'''COPY (WITH bars AS (
                SELECT (t//5)*5+5 AS t,arg_max(price,t) AS price,
                sum(volume) AS volume,sum(buy) AS buy,sum(sell) AS sell,
                count(*)=5 AND max(available)<=(t//5)*5+5 AS good
                FROM raw GROUP BY t//5
            ), lagged AS (SELECT *,lag(price) OVER(ORDER BY t) AS prev,
                lag(t) OVER(ORDER BY t) AS prev_t,lag(good) OVER(ORDER BY t) AS prev_good FROM bars)
            SELECT *,CASE WHEN good AND prev_good AND t-prev_t=5 THEN ln(price/prev) END AS r5
            FROM lagged ORDER BY t) TO {quote(tmp)} (FORMAT PARQUET,COMPRESSION ZSTD,ROW_GROUP_SIZE 65536)''')
            os.replace(tmp,dest)
        finally: db.close()
        persistent.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(dest,persistent.with_suffix('.partial'));os.replace(persistent.with_suffix('.partial'),persistent)
    db=open_db()
    try: bounds=db.execute(f'SELECT min(t),max(t) FROM read_parquet({quote(dest)})').fetchone()
    finally: db.close()
    return dest,tuple(map(int,bounds))

def choose_partitions(bounds,size):
    # Tramos distintos dentro de cada n; reutilizados exactamente entre modelos/semillas/familias.
    n=int(size['n']); count=size['partitions']; warm=max(FEATURE['history_seconds'],86400)
    left=math.ceil((bounds[0]+warm)/60)*60; right=bounds[1]
    right=(right//60)*60
    long_spec=next((s for s in SIZES if s['name']=='muy_lp'),None)
    if long_spec is not None:
        cutoff=right-long_spec['partitions']*long_spec['n']-86400
        if size['name']=='muy_lp':left=max(left,cutoff+3600)
        else:right=cutoff  # Selección LP anterior a TODOS los semestres.
    slots=(right-left)//n
    if slots<count: raise ValueError(f'No caben {count} particiones disjuntas de {n} segundos.')
    rng=np.random.default_rng(PARTITION_SEED+n)
    # Elegir celdas disjuntas; jitter dentro de cada celda conserva la separación.
    edges=np.linspace(left,right,count+1,dtype=np.int64)
    parts=[]
    for j,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        start=int(rng.integers(math.ceil(a/60),math.floor((b-n)/60)+1))*60
        parts.append(dict(partition=j,start=start,end=start+n,n_seconds=n))
    return parts

def split_intervals(part,h,fold='outer'):
    a,b=part['start'],part['end']; n=b-a; embargo=h*60*SPLITS['embargo_horizons']
    train_end=a+int(n*SPLITS['train']); val_end=train_end+int(n*SPLITS['val'])
    test_end=val_end+int(n*SPLITS['test'])
    if fold=='outer':
        edges=[a,train_end,val_end,test_end,b]; names=['train','val','test','wf']
    else:
        # Folds expansivos dentro del 65% train. Outer val/test/wf jamás entrenan estos folds.
        cuts=np.linspace(a+int((train_end-a)*SPLITS['development_initial_fraction']),
                         train_end,SPLITS['folds']+1).astype(int)
        f=int(fold); edges=[a,int(cuts[f]),int(cuts[f+1])]; names=['train','val']
    return {name:(edges[j]+(embargo if j else 0),edges[j+1]) for j,name in enumerate(names)}

def read_segment(path,part):
    left=part['start']-max(FEATURE['history_seconds'],86400)-3600
    db=open_db(); batches=[]
    try:
        relation=db.sql(f'SELECT t,price,r5,volume,buy,sell,good FROM read_parquet({quote(path)}) '
            f'WHERE t BETWEEN {left} AND {part["end"]} ORDER BY t')
        # DuckDB 2.x: streaming desde la relación, no desde execute().
        # Compatibilidad con 1.x sin materializar una Arrow Table completa.
        factory=getattr(relation,'to_arrow_reader',None)
        reader=factory(batch_size=DATA['arrow_batch']) if factory else relation.fetch_record_batch(DATA['arrow_batch'])
        try:
            for batch in reader: batches.append(batch.to_pandas())
        finally: reader.close()
    finally: db.close()
    frame=pd.concat(batches,ignore_index=True); del batches
    # Segmento máximo semestral ~3,3 M filas de 5s, nunca toda la fuente de 113 M filas.
    return frame

def signed_ks(sample,reference,normal=False,reference_sorted=False):
    x=np.sort(np.asarray(sample,dtype=float)); out=np.zeros((3,2))
    if not len(x): return out.ravel()
    if normal:
        sd=x.std(); x=(x-x.mean())/max(sd,1e-12)
        cut=norm.ppf([1/3,2/3]); grid=norm.ppf(np.linspace(.001,.999,FEATURE['ks_grid']))
        cdf=lambda z:ndtr(z)
    else:
        ref=np.asarray(reference,dtype=float)
        if not reference_sorted:ref=np.sort(ref)
        if not len(ref): return out.ravel()
        cut=np.quantile(ref,[1/3,2/3]); grid=ref
        cdf=lambda z:np.searchsorted(ref,z,side='right')/len(ref)
    # Evaluar saltos derechos e izquierdos; grilla de referencia acotada, muestras actuales completas.
    points=np.unique(np.r_[grid,x,cut]); tercile=np.searchsorted(cut,points,side='right')
    delta_r=np.searchsorted(x,points,side='right')/len(x)-cdf(points)
    # En referencia empírica también se consideran límites izquierdos.
    ref_left=ndtr(points) if normal else np.searchsorted(ref,points,side='left')/len(ref)
    delta_l=np.searchsorted(x,points,side='left')/len(x)-ref_left
    for k in range(3):
        take=tercile==k
        if take.any():out[k]=max(0.,delta_r[take].max(),delta_l[take].max()),max(0.,-delta_r[take].min(),-delta_l[take].min())
    return out.ravel()

def sample_past(values,times,end,seconds):
    lo=np.searchsorted(times,end-seconds,side='right'); hi=np.searchsorted(times,end,side='right')
    if hi<=lo:return np.array([])
    idx=np.linspace(lo,hi-1,min(hi-lo,FEATURE['reference_sample']),dtype=int)
    v=values[idx];return v[np.isfinite(v)]

def spectral_context(r):
    # Descomposición de energía de retornos 5s, NO estimador spot de Mancino.
    r=np.asarray(r,dtype=float)
    if len(r)<2 or not np.isfinite(r).all():return np.zeros(4)
    s=np.fft.rfft(r-r.mean()); energy=np.abs(s)**2/len(r)**2
    f=np.fft.rfftfreq(len(r),d=5); bands=[f<=1/3600,(f>1/3600)&(f<=1/300),f>1/300]
    return np.r_[np.log1p(np.sum(r*r)),[np.log1p(energy[m].sum()) for m in bands]]

# Feature layout: r,z,log(c), mean,var,skew,kurt, log(rv5),wavelet energies(3),
# volume,imbalance,hour_sin,hour_cos,count,valid_moments,valid_reference.
MOM_COLS=[0,1,2,3,4,5,6]; VOL_COLS=[7,8,9,10]; AUX_COLS=[11,12,13,14,15,16,17]

def build_features(frame,part,family,checkpoint_dir=None):
    step=FAMILIES[family]; t=frame.t.to_numpy(np.int64); p=frame.price.to_numpy(float)
    r5=frame.r5.to_numpy(float); valid=np.isfinite(r5)&frame.good.to_numpy(bool)
    # Familia de retornos NO solapados, alineada a reloj UTC, solo extremos existentes.
    ends=np.flatnonzero(t%step==0); begin=np.searchsorted(t,t[ends]-step)
    inside=(begin<len(t))&(t[np.minimum(begin,len(t)-1)]==t[ends]-step)
    bad=np.r_[0,np.cumsum(~valid)]
    good=inside&(bad[ends+1]-bad[np.minimum(begin+1,len(t))]==0)
    rt=t[ends]; rv=np.full(len(ends),np.nan)
    rv[good]=np.log(p[ends[good]]/p[begin[good]])
    origins=np.arange(part['start'],part['end'],60,dtype=np.int64)
    X=np.zeros((len(origins),3,18),np.float32); KS=np.zeros((len(origins),3,18),np.float32)
    slow=np.zeros((len(origins),8),np.float32)
    w=pywt.Wavelet(FEATURE['wavelet']); waves=[]; low=np.nan_to_num(r5)
    for j in range(FEATURE['wavelet_levels']):
        spacing=2**j; hi=np.zeros((len(w.dec_hi)-1)*spacing+1); lo=hi.copy()
        hi[::spacing]=np.array(w.dec_hi)/np.sqrt(2);lo[::spacing]=np.array(w.dec_lo)/np.sqrt(2)
        waves.append(lfilter(hi,[1.],low)**2);low=lfilter(lo,[1.],low)
    wavecum=np.vstack([np.r_[0,np.cumsum(v)] for v in waves])
    rvcum=np.r_[0,np.cumsum(np.nan_to_num(r5)**2)]
    flowcum=np.vstack([np.r_[0,np.cumsum(frame[k].fillna(0).to_numpy(float))] for k in ['volume','buy','sell']])
    last_refresh=-np.inf; spec=np.zeros(4)
    chunk=FEATURE['checkpoint_origins']; completed=set()
    if checkpoint_dir is not None:
        checkpoint_dir=Path(checkpoint_dir);checkpoint_dir.mkdir(parents=True,exist_ok=True)
        for a in range(0,len(origins),chunk):
            file=checkpoint_dir/f'block_{a}.pt'
            if file.exists():
                saved=torch.load(file,map_location='cpu',weights_only=False);b=min(a+chunk,len(origins))
                X[a:b]=saved['X'];KS[a:b]=saved['KS'];slow[a:b]=saved['slow'];completed.add(a)
    for i,origin in enumerate(origins):
        if (i//chunk)*chunk in completed:continue
        if origin-last_refresh>=FEATURE['fourier_refresh_seconds']:
            lo=np.searchsorted(t,origin-FEATURE['fourier_seconds'],side='right');hi=np.searchsorted(t,origin,side='right')
            spec=spectral_context(r5[lo:hi]);last_refresh=origin
        historic=np.sort(sample_past(rv,rt,origin,FEATURE['history_seconds']))
        daily=np.sort(sample_past(rv,rt,origin,FEATURE['daily_seconds']))
        dsd=float(np.std(daily)) if len(daily) else 0.
        slow[i]=np.r_[spec,dsd,float(np.mean(daily)) if len(daily) else 0.,len(daily)>0,len(historic)>0]
        for branch,seconds in enumerate(FEATURE['scale_seconds']):
            if branch and seconds==FEATURE['scale_seconds'][0]:
                X[i,branch]=X[i,0];KS[i,branch]=KS[i,0];continue
            # 5min base: un retorno cerrado por bloque mínimo de 5min; nunca interpolar precios futuros.
            width=max(seconds,step)
            a=np.searchsorted(rt,origin-width,side='right');b=np.searchsorted(rt,origin,side='right')
            vals=rv[a:b];vals=vals[np.isfinite(vals)]
            l=np.searchsorted(t,origin-width,side='right');u=np.searchsorted(t,origin,side='right')
            count=len(vals);mean=vals.mean() if count else 0.;var=vals.var() if count else 0.
            centered=vals-mean;skew=(centered**3).mean()/var**1.5 if count>=3 and var>0 else 0.
            kurt=(centered**4).mean()/var**2-3 if count>=4 and var>0 else 0.
            flow=flowcum[:,u]-flowcum[:,l]; hour=origin%86400/86400*2*np.pi
            energies=(wavecum[:,u]-wavecum[:,l])/max(u-l,1)
            X[i,branch]=[vals[-1] if count else 0.,0.,0.,mean,var,skew,kurt,
                np.log1p(rvcum[u]-rvcum[l]),*np.log1p(energies),np.log1p(max(flow[0],0)),
                (flow[1]-flow[2])/max(flow[1]+flow[2],1e-12),np.sin(hour),np.cos(hour),
                count,count>=4,len(historic)>0 and len(daily)>0]
            KS[i,branch]=np.r_[signed_ks(vals,[],True),signed_ks(vals,historic,reference_sorted=True),signed_ks(vals,daily,reference_sorted=True)]
        if i and i%10000==0:print('Features',family,i,'/',len(origins),flush=True)
        if checkpoint_dir is not None and ((i+1)%chunk==0 or i+1==len(origins)):
            a=(i//chunk)*chunk;b=i+1
            atomic_save(checkpoint_dir/f'block_{a}.pt',dict(X=X[a:b].copy(),KS=KS[a:b].copy(),slow=slow[a:b].copy()))
    labels={}; returns={}; persistent={}
    for h in HORIZONS:
        a=np.searchsorted(t,origins); b=np.searchsorted(t,origins+h*60)
        ok=(a<len(t))&(b<len(t)); aa=np.minimum(a,len(t)-1);bb=np.minimum(b,len(t)-1)
        ok&=(t[aa]==origins)&(t[bb]==origins+h*60)&(bad[bb+1]-bad[aa+1]==0)
        out=np.full(len(origins),np.nan);out[ok]=np.log(p[bb[ok]]/p[aa[ok]])
        # La cadencia de etiquetas es h, NO cada minuto.
        out[origins%(h*60)!=0]=np.nan;returns[h]=out
        back=np.searchsorted(t,origins-h*60);back=np.minimum(back,len(t)-1)
        past=np.where(t[back]==origins-h*60,np.log(p[aa]/p[back]),np.nan);persistent[h]=past
        for k in CLASSES:
            y=np.full(len(origins),-1,dtype=np.int64);finite=np.isfinite(out)
            if k==2:
                mask=finite&(out!=0);y[mask]=(out[mask]>0).astype(int)
            else:
                limit=TARGET['neutral_log_bps']/1e4
                y[finite]=np.where(out[finite]<-limit,0,np.where(out[finite]>limit,2,1))
            labels[h,k]=y
    return dict(t=origins,X=X,KS=KS,slow=slow,y=labels,returns=returns,persistent=persistent,
                family_returns=rv,family_times=rt,part=part,family=family)

def indices_for(data,h,k,fold='outer'):
    t=data['t']; y=data['y'][h,k]; result={}
    # Secuencias no salen del tramo; conservador para no ocultar historia extra a n.
    warm=max((s-1)*max(60,b) for s,b in zip(FEATURE['sequence_lengths'],FEATURE['scale_seconds']))
    for name,(a,b) in split_intervals(data['part'],h,fold).items():
        valid=(t>=a)&(t>=data['part']['start']+warm)&(t+h*60<b)&(y>=0)
        idx=np.flatnonzero(valid)
        if len(idx)>1 and np.any(np.diff(t[idx])<h*60):raise AssertionError('Targets solapados.')
        result[name]=idx
    return result

# %%
def fit_transform(data,idx):
    # c y escaladores por fold: nunca se ajustan con val/test/wf.
    t=data['t']; a=t[idx].min(); b=t[idx].max()
    fr=data['family_returns']; ft=data['family_times']
    sample=fr[(ft>=a)&(ft<=b)&np.isfinite(fr)]
    if not len(sample):raise ValueError('Sin retornos de entrenamiento para MAD.')
    c=max(1.4826*np.median(np.abs(sample-np.median(sample))),FEATURE['c_floor'])
    x=data['X'].copy();x[:,:,1]=np.arcsinh(x[:,:,0]/c);x[:,:,2]=np.log(c)
    mean=x[idx].mean(axis=(0,1));std=x[idx].std(axis=(0,1));std=np.maximum(std,1e-8)
    slow=data['slow'];sm=slow[idx].mean(0);ss=np.maximum(slow[idx].std(0),1e-8)
    return dict(c=float(c),mean=mean,std=std,sm=sm,ss=ss)

def sequence_arrays(data,ix,scaler,spec):
    def mask_ks(values):
        shape=values.shape;values=values.copy().reshape(*shape[:-1],3,3,2)
        mode=spec.get('ks','ks0')
        if mode=='ks0' or spec.get('family_drop')=='nodist':values[:]=0
        elif mode=='ksabs':values[...,0]=values.max(-1);values[...,1]=0
        elif mode.startswith('ks-no'):values[...,{'N':0,'H':1,'D':2}[mode[-1]],:,:]=0
        return values.reshape(shape)
    arrays=[]
    for branch,(length,seconds) in enumerate(zip(FEATURE['sequence_lengths'],FEATURE['scale_seconds'])):
        offsets=np.arange(1-length,1)*max(1,seconds//60)
        take=ix[:,None]+offsets
        if take.min()<0:raise ValueError('Contexto de secuencia insuficiente.')
        x=np.array(data['X'][take,branch],copy=True)
        x[:,:,1]=np.arcsinh(x[:,:,0]/scaler['c']);x[:,:,2]=np.log(scaler['c'])
        x=(x-scaler['mean'])/scaler['std']
        if spec.get('family_drop')=='nomom':x[:,:,MOM_COLS]=0
        if spec.get('family_drop')=='novol':x[:,:,VOL_COLS]=0
        if spec.get('input_scope')=='e1':
            x[:,:,3:7]=0;x[:,:,11:18]=0  # E1 realmente compara (r,z,m), sin reintroducir r por la media.
        if not FEATURE['optional_flows']:x[:,:,11:13]=0
        branch_ks=mask_ks(data['KS'][take,branch])
        arrays.append(np.concatenate([x,branch_ks],axis=-1).astype(np.float32))
    ks=mask_ks(data['KS'][ix,0])
    slow=((data['slow'][ix]-scaler['sm'])/scaler['ss']).astype(np.float32)
    if spec.get('input_scope')=='e1':slow[:,5:]=0  # Fourier + volatilidad diaria; no media raw auxiliar.
    if spec.get('family_drop')=='nomom':slow[:,5]=0
    if spec.get('family_drop')=='novol':slow[:]=0
    return arrays,ks.reshape(-1,18),slow

def tensor_batch(data,ix,scaler,spec,device):
    arrays,ks,slow=sequence_arrays(data,ix,scaler,spec)
    return [torch.from_numpy(x).to(device) for x in arrays],torch.from_numpy(ks).to(device),torch.from_numpy(slow).to(device)

def flat_features(data,ix,scaler,spec):
    arrays,ks,slow=sequence_arrays(data,ix,scaler,spec);items=[]
    for x in arrays:
        # Foto aplanada: lags completos, delta, media y desvío de la secuencia.
        items.extend([x.reshape(len(x),-1),x[:,-1]-x[:,0],x.mean(1),x.std(1)])
    return np.concatenate(items+[ks,slow],axis=1).astype(np.float32)

def batches(ix,shuffle=False,seed=0,batch_size=None):
    order=ix.copy()
    if shuffle:np.random.default_rng(seed).shuffle(order)
    size=batch_size or TRAIN['batch_size']
    for a in range(0,len(order),size):yield order[a:a+size]

class InputRepresentation(nn.Module):
    def __init__(self,mode,d):
        super().__init__();self.mode=mode
        self.raw=nn.Linear(1,d);self.z=nn.Linear(1,d)
        self.other=nn.Linear(42,d);self.regime=nn.Linear(12,2*d)
        self.gate=nn.Sequential(nn.Linear(14,d),nn.SiLU(),nn.Linear(d,d))
    def forward(self,x,slow):
        context=slow[:,None,:].expand(-1,x.shape[1],-1)
        m=torch.cat([x[...,7:11],context],-1)
        r=self.raw(x[...,:1]);z=self.z(x[...,1:2]);other=self.other(torch.cat([x[...,2:],context],-1))
        if self.mode=='rzm':return r+z+other
        if self.mode=='zm':return z+other
        if self.mode=='rfilm':
            gamma,beta=self.regime(m).chunk(2,-1)
            return r+(1+torch.tanh(gamma))*z+beta+other
        gate=torch.sigmoid(self.gate(torch.cat([m,x[...,3:5]],-1)))
        return gate*r+(1-gate)*z+other

class MultiScaleModel(nn.Module):
    def __init__(self,spec,classes):
        super().__init__();self.spec=spec;self.classes=classes
        d=spec['hidden'];layers=spec['layers'];self.d=d;self.layers=layers
        self.input=InputRepresentation(spec['representation'],d)
        count=1 if spec.get('encoder')=='shr' else 3
        self.branches=nn.ModuleList([nn.LSTM(d,d,layers,batch_first=True,
            dropout=spec['dropout'] if layers>1 else 0.) for _ in range(count)])
        self.scale=nn.Embedding(3,d);self.family_embedding=nn.Embedding(2,d)
        self.state=nn.Linear(8,2*layers*d);self.film=nn.Linear(8,2*d)
        self.ks_value=nn.Linear(1,d);self.ks_ref=nn.Embedding(3,d)
        self.ks_tercile=nn.Embedding(3,d);self.ks_sign=nn.Embedding(2,d)
        self.attn=nn.MultiheadAttention(d,spec.get('attention_heads',4),dropout=spec['dropout'],batch_first=True)
        self.norm=nn.LayerNorm(d);self.cat=nn.Linear(21*d,d)
        self.linear=nn.Linear(d,classes);self.log_tau=nn.Parameter(torch.tensor(0.))
        self.ordinal_base=nn.Parameter(torch.tensor(-.5));self.ordinal_gap=nn.Parameter(torch.tensor(0.))
        self.drop=nn.Dropout(spec['dropout'])
    def encode(self,seq,ks,slow):
        toks=[];context=self.spec.get('context','c0')
        for j,x in enumerate(seq):
            direct_slow=slow if self.spec.get('input_scope')=='e1' else torch.zeros_like(slow)
            inp=self.input(x,direct_slow)+self.scale.weight[j]
            state=None
            if context in ['ch0','cboth']:
                init=self.state(slow).reshape(len(slow),2,self.layers,self.d).permute(1,2,0,3).contiguous()
                state=(init[0],init[1])
            branch=self.branches[0 if self.spec.get('encoder')=='shr' else j]
            _,(h,_)=branch(inp,state);v=h[-1]
            if context in ['cfilm','cboth']:
                gamma,beta=self.film(slow).chunk(2,-1);v=(1+torch.tanh(gamma))*v+beta
            toks.append(v+self.family_embedding.weight[0])
        tokens=torch.stack(toks,1)
        ids=torch.arange(18,device=ks.device)
        kt=self.ks_value(ks[...,None])+self.ks_ref(ids//6)[None]+self.ks_tercile(ids%6//2)[None]+self.ks_sign(ids%2)[None]+self.family_embedding.weight[1]
        active=torch.ones((len(ks),21),dtype=torch.bool,device=ks.device)
        mode=self.spec.get('ks','ks0')
        if mode=='ks0' or self.spec.get('family_drop')=='nodist':active[:,3:]=False
        elif mode=='ksabs':active[:,3:][:,ids%2==1]=False
        elif mode.startswith('ks-no'):active[:,3:][:,ids//6=={'N':0,'H':1,'D':2}[mode[-1]]]=False
        tokens=torch.cat([tokens,kt],1)*active[...,None]
        if self.spec.get('fusion')=='cat':return torch.tanh(self.cat(tokens.flatten(1)))
        output,_=self.attn(tokens,tokens,tokens,key_padding_mask=~active,need_weights=False)
        output=self.norm(tokens+output)*active[...,None]
        return output.sum(1)/active.sum(1,keepdim=True)
    def logits(self,z,prototypes=None):
        if self.spec['head']=='lin':return self.linear(self.drop(z))
        if prototypes is None:raise ValueError('Prototipos históricos ausentes.')
        tau=F.softplus(self.log_tau)+1e-4
        if self.spec['head']=='peuc':return -(z[:,None].float()-prototypes[None].float()).square().mean(-1)/tau
        return (F.normalize(z.float(),dim=-1)@F.normalize(prototypes.float(),dim=-1).T-1)/tau
    def probabilities(self,logits):
        if self.spec['loss']!='ord':return logits.float().softmax(-1)
        # CORAL: un score compartido, umbrales ordenados, probabilidades coherentes.
        score=logits[:,-1]-logits[:,0]
        cuts=torch.stack([self.ordinal_base,self.ordinal_base+F.softplus(self.ordinal_gap)])
        q=torch.sigmoid(score[:,None]-cuts)
        return torch.stack([1-q[:,0],q[:,0]-q[:,1],q[:,1]],-1).clamp_min(1e-8)
    def forward(self,seq,ks,slow,prototypes=None):return self.logits(self.encode(seq,ks,slow),prototypes)

def criterion(model,logits,y,weights):
    mode=model.spec['loss']
    if mode=='ord':
        score=logits[:,-1]-logits[:,0]
        cuts=torch.stack([model.ordinal_base,model.ordinal_base+F.softplus(model.ordinal_gap)])
        target=(y[:,None]>torch.arange(2,device=y.device)).float()
        return F.binary_cross_entropy_with_logits(score[:,None]-cuts,target)
    if mode=='foc':
        ce=F.cross_entropy(logits.float(),y,reduction='none')
        return ((1-torch.exp(-ce))**LOSS_CFG['focal_gamma']*ce).mean()
    return F.cross_entropy(logits.float(),y,weight=weights if mode=='cew' else None,
        label_smoothing=LOSS_CFG['label_smoothing'] if mode=='ls' else 0.)

def select_support(data,train,h,k):
    # Reserva histórica anterior a TODAS las queries de entrenamiento del modelo prototípico.
    boundary=data['t'][train[0]]+int((data['t'][train[-1]]-data['t'][train[0]])*.25)
    support=train[data['t'][train]+h*60<boundary]
    query=train[data['t'][train]>=boundary]
    y=data['y'][h,k];chosen=[]
    for c in range(k):
        pool=support[y[support]==c]
        if not len(pool):raise ValueError(f'Historia de soporte sin clase {c}; no fabricar prototipos.')
        chosen.extend(pool[np.linspace(0,len(pool)-1,min(len(pool),TRAIN['proto_support_per_class']),dtype=int)])
    if not len(query):raise ValueError('Sin queries después del soporte histórico.')
    return np.sort(chosen),query

def prototypes(model,data,support,scaler,spec,h,k,device,training=False):
    vectors=[];y=data['y'][h,k]
    for c in range(k):
        pool=support[y[support]==c]
        if training and len(pool)>TRAIN['proto_batch_per_class']:
            pool=np.random.choice(pool,TRAIN['proto_batch_per_class'],replace=False)
        encoded=[]
        for ix in batches(pool):encoded.append(model.encode(*tensor_batch(data,ix,scaler,spec,device)))
        vectors.append(torch.cat(encoded).mean(0))
    return torch.stack(vectors)

def predict_neural(model,data,idx,scaler,spec,h,k,support,device,embedding=False):
    model.eval();out=[]
    with torch.inference_mode():
        proto=prototypes(model,data,support,scaler,spec,h,k,device) if spec['head']!='lin' and not embedding else None
        for ix in batches(idx):
            with torch.autocast(device_type=device.type,enabled=TRAIN['amp'] and device.type=='cuda'):
                z=model.encode(*tensor_batch(data,ix,scaler,spec,device))
                p=z if embedding else model.probabilities(model.logits(z,proto))
            out.append(p.float().cpu().numpy())
    return np.concatenate(out) if out else np.empty((0,model.d if embedding else k),np.float32)

def train_neural(data,indices,spec,h,k,seed,folder):
    traincfg=dict(TRAIN,**spec.get('training',{}))
    seed_all(seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if TRAIN['require_gpu'] and device.type!='cuda':raise RuntimeError('Seleccionar GPU en Colab.')
    train=indices['train'];val=indices['val'];y=data['y'][h,k]
    if len(train)<8 or len(val)<2 or len(np.unique(y[train]))<k:raise ValueError('Split sin suficientes observaciones/clases.')
    scaler=fit_transform(data,train);support=np.array([],dtype=int)
    if spec['head']!='lin':support,train=select_support(data,train,h,k)
    model=MultiScaleModel(spec,k).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=traincfg['lr'],weight_decay=traincfg['weight_decay'])
    amp=torch.amp.GradScaler('cuda',enabled=traincfg['amp'] and device.type=='cuda')
    counts=np.bincount(y[train],minlength=k);weights=torch.tensor(len(train)/(k*np.maximum(counts,1)),dtype=torch.float32,device=device)
    folder.mkdir(parents=True,exist_ok=True);checkpoint=folder/'state.pt'
    epoch0=0;best=np.inf;stale=0;beststate=None;history=[]
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['signature']!=SIGNATURE:raise ValueError('Checkpoint incompatible.')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);amp.load_state_dict(state['amp'])
        for v in optimizer.state.values():
            for key,x in v.items():
                if torch.is_tensor(x):v[key]=x.to(device)
        epoch0=state['epoch']+1;best=state['best'];stale=state['stale'];beststate=state['beststate'];history=state['history']
        np.random.set_state(state['np_rng']);random.setstate(state['py_rng']);torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda' and state['cuda_rng'] is not None:torch.cuda.set_rng_state_all(state['cuda_rng'])
        if state.get('done'):epoch0=traincfg['epochs']
    for epoch in range(epoch0,traincfg['epochs']):
        if stale>=traincfg['patience']:break
        model.train();total=0.;nobs=0
        for ix in batches(train,True,seed+epoch,batch_size=traincfg['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=traincfg['amp'] and device.type=='cuda'):
                proto=prototypes(model,data,support,scaler,spec,h,k,device,True) if spec['head']!='lin' else None
                logits=model(*tensor_batch(data,ix,scaler,spec,device),prototypes=proto)
                target=torch.as_tensor(y[ix],device=device);loss=criterion(model,logits,target,weights)
            if not torch.isfinite(loss):raise FloatingPointError('Loss no finita; no se publica resultado.')
            amp.scale(loss).backward();amp.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),traincfg['clip_norm'])
            amp.step(optimizer);amp.update();total+=loss.item()*len(ix);nobs+=len(ix)
        model.eval();vl=0.;nv=0
        with torch.inference_mode():
            proto=prototypes(model,data,support,scaler,spec,h,k,device) if spec['head']!='lin' else None
            for ix in batches(val):
                logits=model(*tensor_batch(data,ix,scaler,spec,device),prototypes=proto)
                loss=criterion(model,logits,torch.as_tensor(y[ix],device=device),weights)
                vl+=loss.item()*len(ix);nv+=len(ix)
        vl/=nv;history.append(dict(epoch=epoch+1,loss=total/nobs,val_loss=vl))
        if not math.isfinite(vl):raise FloatingPointError('Validación no finita; revisar LR/escala.')
        if vl<best-traincfg['min_delta']:
            best=vl;stale=0;beststate={key:v.detach().cpu().clone() for key,v in model.state_dict().items()}
        else:stale+=1
        atomic_save(checkpoint,dict(signature=SIGNATURE,epoch=epoch,best=best,stale=stale,
            model={key:v.detach().cpu() for key,v in model.state_dict().items()},optimizer=optimizer.state_dict(),
            amp=amp.state_dict(),beststate=beststate,history=history,scaler=scaler,support=support,
            np_rng=np.random.get_state(),py_rng=random.getstate(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
            done=stale>=traincfg['patience'] or epoch+1==traincfg['epochs']))
        print(folder.name,'epoch',epoch+1,'val_loss',round(vl,6),flush=True)
    model.load_state_dict(beststate)
    bestrow=min(history,key=lambda x:x['val_loss'])
    return dict(model=model,scaler=scaler,support=support,device=device,
                fit_n=len(indices['train']),loss=bestrow['loss'],val_loss=best,epochs=len(history))

def train_classic(data,indices,spec,h,k,seed):
    train=indices['train'];val=indices['val'];y=data['y'][h,k]
    if not len(train) or not len(val) or len(np.unique(y[train]))<k:raise ValueError('Faltan clases o muestras.')
    scaler=fit_transform(data,train)
    est_gb=len(train)*1200*4/1024**3
    if est_gb>TRAIN['max_flat_gb']:raise MemoryError('Matriz aplanada supera el presupuesto configurable.')
    x=flat_features(data,train,scaler,spec);v=flat_features(data,val,scaler,spec)
    kind=spec['kind']
    if kind=='logit':model=LogisticRegression(**LOGIT_CFG,random_state=seed).fit(x,y[train])
    elif kind=='xgb':
        cfg=XGB_CFG.copy()
        if not TRAIN['require_gpu'] and not torch.cuda.is_available():cfg['device']='cpu'
        model=xgb.XGBClassifier(**cfg,random_state=seed,objective='multi:softprob',num_class=k,eval_metric='mlogloss')
        model.fit(x,y[train],eval_set=[(v,y[val])],verbose=False)
    else:model=int(np.bincount(y[train],minlength=k).argmax())
    fit=dict(model=model,scaler=scaler,fit_n=len(train),epochs=getattr(model,'best_iteration',0),loss=np.nan,val_loss=np.nan)
    fit['loss']=log_loss(y[train],predict_classic(fit,data,train,spec,h,k),labels=list(range(k)))
    fit['val_loss']=log_loss(y[val],predict_classic(fit,data,val,spec,h,k),labels=list(range(k)))
    return fit

def predict_classic(fit,data,idx,spec,h,k):
    if spec['kind'] in ['majority','persistence']:
        if spec['kind']=='majority':pred=np.full(len(idx),fit['model'])
        else:
            r=data['persistent'][h][idx];lim=TARGET['neutral_log_bps']/1e4
            pred=(r>0).astype(int) if k==2 else np.where(r<-lim,0,np.where(r>lim,2,1))
            pred[~np.isfinite(r)]=fit['model']
            if k==2:pred[r==0]=fit['model']
        # One-hot, métricas log-loss con clipping numérico explícito al evaluar.
        return np.eye(k)[pred]
    return fit['model'].predict_proba(flat_features(data,idx,fit['scaler'],spec))

# %%
from filelock import FileLock

MASTER_CACHE={};MASTER_DIRTY={};MASTER_LAST={}

def master_path(n):return OUT/f'tabla_maestra_n{n}.{OUTPUT_CFG["master_format"]}'

def read_master(n):
    if n in MASTER_CACHE:return pd.DataFrame(list(MASTER_CACHE[n].values()))
    path=master_path(n)
    df=(pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path)) if path.exists() else pd.DataFrame()
    MASTER_CACHE[n]={r['result_key']:r for r in df.to_dict('records')}
    return df

def flush_masters(force=False):
    for n in list(MASTER_DIRTY):
        if not MASTER_DIRTY[n]:continue
        if not force and MASTER_DIRTY[n]<OUTPUT_CFG['flush_every'] and time.monotonic()-MASTER_LAST.get(n,0)<OUTPUT_CFG['flush_seconds']:continue
        frame=read_master(n);frame['indice']=np.arange(1,len(frame)+1)
        for key in ['fold','seed']:
            if key in frame:frame[key]=frame[key].astype(str)
        path=master_path(n)
        if path.suffix=='.parquet':
            tmp=path.with_suffix('.tmp.parquet');pq.write_table(pa.Table.from_pandas(frame,preserve_index=False),tmp,compression='zstd');os.replace(tmp,path)
        else:atomic_csv(path,frame)
        MASTER_DIRTY[n]=0;MASTER_LAST[n]=time.monotonic()

def upsert_master(row):
    n=row['n_segundos']
    if n not in MASTER_CACHE:read_master(n)
    MASTER_CACHE[n][row['result_key']]=row
    MASTER_DIRTY[n]=MASTER_DIRTY.get(n,0)+1;flush_masters()

def model_id(spec,h,k,seed,part,fold,family):
    model=spec.get('kind','lstm')
    if model=='lstm' and spec.get('encoder')=='ms':model='lstmms'
    codes=[spec.get(key,'na') for key in ['head','encoder','fusion','context','ks','family_drop','loss','representation']]
    seed_tag=f'{seed:03d}' if isinstance(seed,(int,np.integer)) else str(seed)
    return f'{h:02d}_{model}_{"-".join(codes)}_fam{family}_c{k}_n{part["n_seconds"]}_p{part["partition"]:02d}_f{fold}_v{SIGNATURE[:8]}_s{seed_tag}'

def evaluate_metrics(y,prob,k,t,h=None):
    p=np.clip(np.asarray(prob,dtype=float),1e-12,1.);p/=p.sum(1,keepdims=True)
    if not np.isfinite(p).all():raise ValueError('Probabilidades no finitas.')
    pred=p.argmax(1);one=np.eye(k)[y];err=p-one
    residual=y-p[:,1] if k==2 else (y-1)-(p[:,2]-p[:,0])
    # No formar diferencias sobre saltos, cambios de partición ni retornos excluidos por cero.
    dt=np.diff(t); contiguous=dt==(h*60 if h else dt.min()) if len(dt) else np.array([],bool)
    den=np.sum(residual**2);dw=np.sum(np.diff(residual)[contiguous]**2)/den if den else np.nan
    counts=np.bincount(y,minlength=k)
    return dict(log_loss=log_loss(y,p,labels=list(range(k))),brier=np.square(err).sum(1).mean(),
        rmse=np.sqrt(np.square(err).mean()),mae=np.abs(err).mean(),durbin_watson=dw,
        macro_f1=f1_score(y,pred,labels=list(range(k)),average='macro',zero_division=0),
        balanced_acc=recall_score(y,pred,labels=np.unique(y),average='macro',zero_division=0),
        classes_present=int((counts>0).sum()),class_counts=json.dumps(counts.tolist()),
        class_proportions=json.dumps((counts/max(len(y),1)).tolist()),dw_pairs=int(contiguous.sum()))

def confusion_png(path,y,p,k,title):
    cm=confusion_matrix(y,np.argmax(p,axis=1),labels=list(range(k)))
    normalized=cm/np.maximum(cm.sum(1,keepdims=True),1)
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),constrained_layout=True)
    labels=['baja','sube'] if k==2 else ['baja','neutral','sube']
    for ax,values,caption in zip(axes,[cm,normalized],['Conteos','Normalizada por clase real']):
        ax.imshow(values,cmap='Blues');ax.set(xticks=range(k),yticks=range(k),xticklabels=labels,yticklabels=labels,
            xlabel='Predicción',ylabel='Real',title=caption)
        for i in range(k):
            for j in range(k):ax.text(j,i,str(values[i,j]) if caption=='Conteos' else f'{values[i,j]:.2f}',ha='center',va='center')
    fig.suptitle(title,fontsize=8);tmp=Path(path).with_suffix('.tmp.png');fig.savefig(tmp,dpi=140);plt.close(fig);os.replace(tmp,path)

def report_result(data,idx,p,spec,h,k,seed,fold,experiment,fit,split):
    part=data['part'];mid=model_id(spec,h,k,seed,part,fold,data['family'])
    key=digest([SIGNATURE,experiment,mid,split]);y=data['y'][h,k][idx]
    if not len(y):raise ValueError('Split vacío: '+split)
    row=dict(result_key=key,campaign=SIGNATURE,experimento=experiment,modelo_id=mid,
        h=h,clases=k,split=split,fold=fold,seed=seed,familia=data['family'],
        n=len(y),n_segundos=part['n_seconds'],particion=part['partition'],
        inicio_utc=pd.to_datetime(part['start'],unit='s',utc=True).isoformat(),
        fin_utc=pd.to_datetime(part['end'],unit='s',utc=True).isoformat(),
        **{'fit:N':fit['fit_n']},loss=fit.get('loss',np.nan),val_loss=fit.get('val_loss',np.nan),
        epochs=fit.get('epochs',0),c_asinh=fit.get('scaler',{}).get('c',np.nan),
        status='complete',spec_json=json.dumps(spec,sort_keys=True),
        seed_std_log_loss=fit.get('seed_std_log_loss',np.nan),
        source_sha256=SOURCE_SHA256,config_json=json.dumps({'target':TARGET,'feature':FEATURE,
        'train':TRAIN,'splits':SPLITS,'seeds':CAMPAIGN_SEEDS},sort_keys=True))
    row.update(evaluate_metrics(y,p,k,data['t'][idx],h));path=OUT/f'{mid}_{experiment}_{split}_cm.png'
    confusion_png(path,y,p,k,f'{mid} | {split}');row['confusion_png']=path.name
    upsert_master(row)
    print(experiment,mid,split,'N=',len(idx),'logloss=',round(row['log_loss'],5),flush=True)
    return row

def record_skip(data,spec,h,k,seed,fold,experiment,error,split='none'):
    mid=model_id(spec,h,k,seed,data['part'],fold,data['family'])
    row=dict(result_key=digest([SIGNATURE,experiment,mid,'skipped',split]),campaign=SIGNATURE,
        experimento=experiment,modelo_id=mid,h=h,clases=k,fold=fold,seed=seed,
        familia=data['family'],n_segundos=data['part']['n_seconds'],particion=data['part']['partition'],
        split=split,n=0,status='insufficient_data',reason=str(error),spec_json=json.dumps(spec,sort_keys=True))
    upsert_master(row);print('SIN AJUSTE:',mid,str(error),flush=True)

def show_distributions(data,idx,h,k):
    rows=[]
    for split,ix in idx.items():
        counts=np.bincount(data['y'][h,k][ix],minlength=k)
        rows.append(dict(split=split,n=len(ix),**{f'clase_{j}':int(v) for j,v in enumerate(counts)}))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

def model_specs_e1():
    result=[]
    for name,config in E1_MODELS.items():
        if E1_ENABLED.get(name,False):
            spec=dict(E2_REF,**config);spec.update(kind='lstm',encoder='shr',fusion='cat',context='c0',
                ks='ks0',head='lin',loss='ce',axis='input',variant=name,input_scope='e1')
            result.append(spec)
    return result

def model_specs_e2(representation='zm'):
    ref=dict(E2_REF,kind='lstm',axis='REF',variant='REF',representation=representation)
    result=[ref];seen={digest({k:v for k,v in ref.items() if k not in ['axis','variant']})}
    for axis,(key,levels) in E2_AXES.items():
        if not AXIS_ENABLED[axis]:continue
        for value in levels:
            s=dict(ref);s.update({key:value,'axis':axis,'variant':axis+'_'+value})
            unique=digest({k:v for k,v in s.items() if k not in ['axis','variant']})
            if unique not in seen:result.append(s);seen.add(unique)
    return result

# Sobrescrituras por modelo, independientes de la plantilla REF.
# Se pueden editar hidden/layers/dropout/attention_heads en cada entrada del notebook.
MODEL_OVERRIDES = {}

def apply_overrides(spec):
    result=dict(spec);result.update(MODEL_OVERRIDES.get(spec['variant'],{}))
    if spec['kind']=='lstm':
        switches=E1_ENABLED if spec.get('input_scope')=='e1' else E2_MODEL_ENABLED
        result['enabled']=switches.get(spec['variant'],False)
    return result

def baseline_specs():
    base=dict(E2_REF,head='lin',loss='ce',kind='majority',axis='baseline',variant='majority')
    return [dict(base,kind=kind,variant=kind) for kind in ['majority','persistence','logit','xgb'] if BASELINE_ENABLED.get(kind,False)]

def fit_job(data,indices,spec,h,k,seed,folder):
    if spec['kind']=='lstm':return train_neural(data,indices,spec,h,k,seed,folder)
    saved=folder/'classic.pt'
    if saved.exists():return torch.load(saved,weights_only=False,map_location='cpu')
    seed_all(seed);fit=train_classic(data,indices,spec,h,k,seed);atomic_save(saved,fit);return fit

def predict_job(fit,data,idx,spec,h,k):
    if spec['kind']=='lstm':return predict_neural(fit['model'],data,idx,fit['scaler'],spec,h,k,fit['support'],fit['device'])
    return predict_classic(fit,data,idx,spec,h,k)

def run_job(data,spec,h,k,seed,fold,experiment,holdouts=False):
    indices=indices_for(data,h,k,fold);mid=model_id(spec,h,k,seed,data['part'],fold,data['family'])
    folder=CHECKPOINTS/experiment/digest(mid);folder.mkdir(parents=True,exist_ok=True)
    requested=['train','val']+((list(holdouts) if isinstance(holdouts,(list,tuple)) else ['test','wf']) if holdouts and fold=='outer' else [])
    # Persistir probabilidades, índices y métricas por split ANTES de seguir al siguiente.
    ready={};fit=None
    try:
        if not (len(indices['train'])>=8 and len(indices['val'])>=2):raise ValueError('Train<8 o val<2 después de purga/embargo.')
        show_distributions(data,indices,h,k)
        for split in requested:
            ix=indices[split];cache=folder/(split+'.pt')
            if split=='train' and spec['kind']=='lstm' and spec['head']!='lin':
                _,ix=select_support(data,ix,h,k)  # No puntuar el soporte contra su propio centroide.
            if not len(ix):
                record_skip(data,spec,h,k,seed,fold,experiment,'Split vacío después de purga/embargo.',split);continue
            if cache.exists():
                item=torch.load(cache,map_location='cpu',weights_only=False)
                if not np.array_equal(item['idx'],ix):raise RuntimeError('Checkpoint de índices incompatible.')
            else:
                if fit is None:fit=fit_job(data,indices,spec,h,k,seed,folder)
                p=predict_job(fit,data,ix,spec,h,k)
                item=dict(idx=ix,p=p,fit={key:fit[key] for key in ['fit_n','loss','val_loss','epochs','scaler']})
                atomic_save(cache,item)
            # Repara una interrupción entre checkpoint y publicación de tabla/PNG.
            done=folder/(split+'.published')
            if not done.exists() or not (OUT/f'{mid}_{experiment}_{split}_cm.png').exists() or not master_path(data['part']['n_seconds']).exists():
                row=report_result(data,ix,item['p'],spec,h,k,seed,fold,experiment,item['fit'],split)
                done.write_text(json.dumps(row,default=str),encoding='utf8')
            else:
                row=json.loads(done.read_text(encoding='utf8'))
                n=data['part']['n_seconds']
                if n not in MASTER_CACHE:read_master(n)
                if row['result_key'] not in MASTER_CACHE[n]:upsert_master(row)
            ready[split]=item
    except ValueError as e:
        record_skip(data,spec,h,k,seed,fold,experiment,e)
    finally:
        flush_masters(force=True)
        del fit;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    return ready

def soft_vote(data,spec,h,k,fold,experiment,results):
    if not ENSEMBLE_ENABLED['soft_voting'] or len(results)!=len(CAMPAIGN_SEEDS):return
    for split in set.intersection(*(set(r) for r in results)):
        mid=model_id(spec,h,k,'ens',data['part'],fold,data['family'])
        marker=CHECKPOINTS/'voting'/f'{digest([experiment,mid,split])}.pt'
        if marker.exists() and (OUT/f'{mid}_{experiment}_{split}_cm.png').exists():
            row=torch.load(marker,map_location='cpu',weights_only=False);upsert_master(row);continue
        items=[r[split] for r in results];idx=items[0]['idx']
        if not all(np.array_equal(idx,item['idx']) for item in items):raise AssertionError('Soft voting con orígenes distintos.')
        p=np.mean([v['p'] for v in items],axis=0);fit=dict(items[0]['fit'])
        for metric in ['loss','val_loss','epochs']:
            fit[metric]=float(np.mean([v['fit'].get(metric,np.nan) for v in items]))
        logs=[evaluate_metrics(data['y'][h,k][idx],v['p'],k,data['t'][idx])['log_loss'] for v in items]
        fit['seed_std_log_loss']=float(np.std(logs,ddof=1))
        row=report_result(data,idx,p,spec,h,k,'ens',fold,experiment,fit,split)
        atomic_save(marker,row)
    flush_masters(force=True)

def rank_specs(data,experiment,h,k,allowed):
    df=read_master(data['part']['n_seconds'])
    if not len(df):return []
    q=df[(df.campaign==SIGNATURE)&(df.experimento==experiment)&(df.status=='complete')&
        (df.split=='val')&(df.fold.astype(str)=='outer')&(df.h==h)&(df.clases==k)&
        (df.familia==data['family'])&(df.particion==data['part']['partition'])&(df.seed.astype(str)!='ens')]
    q=q[q.spec_json.isin([json.dumps(s,sort_keys=True) for s in allowed])]
    if not len(q):return []
    rank=q.groupby('spec_json').agg(log_loss=('log_loss','mean'),brier=('brier','mean'),seeds=('seed','nunique'))
    rank=rank[rank.seeds==len(CAMPAIGN_SEEDS)].sort_values(['log_loss','brier'])
    return [json.loads(s) for s in rank.head(ENSEMBLE_CFG['top_k']).index]

# %%
MODEL_OVERRIDES['REF'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['A_lin'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['A_pcos'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['G_cew'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['G_foc'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['G_ord'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['G_ls'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['E_ks0'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['E_ksabs'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['E_ks-noN'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['E_ks-noH'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['E_ks-noD'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['B_shr'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['C_cat'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['D_c0'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['D_ch0'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['D_cfilm'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['F_nomom'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['F_nodist'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
MODEL_OVERRIDES['F_novol'] = dict(hidden=64, layers=2, dropout=.15, attention_heads=4,
    training=dict(TRAIN, lr=3e-4, batch_size=128, epochs=30, patience=5, weight_decay=1e-4))

# %%
def oof_indices(data,outer,h,k):
    # OOF estrictamente dentro del entrenamiento exterior.
    base=outer['train'];t=data['t'];first=t[base[0]];last=t[base[-1]]+h*60+1
    edges=np.linspace(first+(last-first)*.45,last,ENSEMBLE_CFG['oof_folds']+1).astype(int)
    for j,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        before=base[t[base]+h*60<a-h*60]
        if len(before)<16:continue
        cut=t[before[0]]+int((t[before[-1]]-t[before[0]])*.8)
        train=before[t[before]+h*60<cut]
        val=before[(t[before]>=cut+h*60)&(t[before]+h*60<a-h*60)]
        test=base[(t[base]>=a)&(t[base]+h*60<b)]
        if len(train)>=8 and len(val)>=2 and len(test):yield j,dict(train=train,val=val,oof=test)

def train_ensemble(data,indices,base_spec,h,k,seed,folder,kind):
    # Cada submodelo tiene su propio checkpoint y escalador por fold.
    model_spec=dict(base_spec,kind='lstm');xspec=dict(base_spec,kind='xgb',head='lin',loss='ce')
    final_model=fit_job(data,indices,model_spec,h,k,seed,folder/'final_lstm')
    if kind=='emb':
        train=indices['train'];val=indices['val']
        if model_spec['head']!='lin':_,train=select_support(data,train,h,k)
        def emb(ix):return predict_neural(final_model['model'],data,ix,final_model['scaler'],model_spec,h,k,
            final_model['support'],final_model['device'],embedding=True)
        x=emb(train);v=emb(val);y=data['y'][h,k]
        cfg=XGB_CFG.copy()
        if not TRAIN['require_gpu'] and not torch.cuda.is_available():cfg['device']='cpu'
        meta=xgb.XGBClassifier(**cfg,objective='multi:softprob',num_class=k,random_state=seed,eval_metric='mlogloss')
        cache=folder/'embedding_xgb.pt'
        if cache.exists():meta=torch.load(cache,map_location='cpu',weights_only=False)
        else:meta.fit(x,y[train],eval_set=[(v,y[val])],verbose=False);atomic_save(cache,meta)
        predictions={name:dict(idx=(train if name=='train' else ix),
            p=meta.predict_proba(emb(train if name=='train' else ix))) for name,ix in indices.items() if len(ix)}
    else:
        oofx=[];oofy=[];oofi=[]
        for fold,ixs in oof_indices(data,indices,h,k):
            cache=folder/f'oof_{fold}.pt'
            if cache.exists():item=torch.load(cache,map_location='cpu',weights_only=False)
            else:
                nnfit=fit_job(data,ixs,model_spec,h,k,seed,folder/f'oof_{fold}_lstm')
                xfit=fit_job(data,ixs,xspec,h,k,seed,folder/f'oof_{fold}_xgb')
                idx=ixs['oof'];features=np.concatenate([predict_job(nnfit,data,idx,model_spec,h,k),predict_job(xfit,data,idx,xspec,h,k)],1)
                item=dict(idx=idx,x=features,y=data['y'][h,k][idx]);atomic_save(cache,item)
                del nnfit,xfit;gc.collect()
            oofx.append(item['x']);oofy.append(item['y']);oofi.append(item['idx'])
        if not oofx:raise ValueError('No hay folds OOF viables para stacking.')
        ox=np.concatenate(oofx);oy=np.concatenate(oofy);oi=np.concatenate(oofi)
        if len(np.unique(oy))<k:raise ValueError('OOF sin todas las clases; stacking omitido.')
        cache=folder/'meta_logit.pt'
        if cache.exists():meta=torch.load(cache,map_location='cpu',weights_only=False)
        else:meta=LogisticRegression(**LOGIT_CFG,random_state=seed).fit(ox,oy);atomic_save(cache,meta)
        xfit=fit_job(data,indices,xspec,h,k,seed,folder/'final_xgb')
        predictions={'train':dict(idx=oi,p=meta.predict_proba(ox))}
        for name,ix in indices.items():
            if name=='train' or not len(ix):continue
            features=np.concatenate([predict_job(final_model,data,ix,model_spec,h,k),predict_job(xfit,data,ix,xspec,h,k)],1)
            predictions[name]=dict(idx=ix,p=meta.predict_proba(features))
        del xfit
    meta_info=dict(fit_n=len(indices['train']),epochs=final_model['epochs'],scaler=final_model['scaler'])
    meta_info['loss']=log_loss(data['y'][h,k][predictions['train']['idx']],predictions['train']['p'],labels=list(range(k)))
    meta_info['val_loss']=log_loss(data['y'][h,k][predictions['val']['idx']],predictions['val']['p'],labels=list(range(k)))
    for item in predictions.values():item['fit']=meta_info
    del final_model;gc.collect()
    return predictions

def run_ensemble(data,base_spec,h,k,seed,kind,holdouts=()):
    spec=dict(base_spec,kind=kind,axis='H',variant=kind+'_'+base_spec['variant'])
    mid=model_id(spec,h,k,seed,data['part'],'outer',data['family'])
    folder=CHECKPOINTS/'E2'/digest(mid);folder.mkdir(parents=True,exist_ok=True)
    cache=folder/'predictions.pt';indices=indices_for(data,h,k)
    requested=['train','val']+list(holdouts)
    try:
        # No calcular siquiera probabilidades wf antes de congelar ganadores.
        filtered={key:indices[key] for key in requested}
        existing=torch.load(cache,map_location='cpu',weights_only=False) if cache.exists() else {}
        if any(key not in existing for key in requested):
            existing.update(train_ensemble(data,filtered,base_spec,h,k,seed,folder,kind));atomic_save(cache,existing)
        for split in requested:
            if split not in existing:continue
            item=existing[split];report_result(data,item['idx'],item['p'],spec,h,k,seed,'outer','E2',item['fit'],split)
        return spec,{key:existing[key] for key in requested if key in existing}
    except ValueError as e:
        record_skip(data,spec,h,k,seed,'outer','E2',e);return spec,{}

def reference_e1_winners(family,h,k):
    # Muy LP usa solo validación E1 LP; jamás el test ni wf, ni resultados del semestre.
    df=read_master(3888000)
    if not len(df):raise ValueError('Falta tabla E1 LP para seleccionar top 2 del semestre.')
    q=df[(df.campaign==SIGNATURE)&(df.experimento=='E1')&(df.status=='complete')&
        (df.split=='val')&(df.fold.astype(str)=='outer')&(df.familia==family)&(df.h==h)&(df.clases==k)&(df.seed.astype(str)!='ens')]
    rank=q.groupby('spec_json').agg(log_loss=('log_loss','mean'),brier=('brier','mean'),count=('seed','size')).sort_values(['log_loss','brier'])
    expected=next(s['partitions'] for s in SIZES if s['n']==3888000)*len(CAMPAIGN_SEEDS)
    rank=rank[rank['count']==expected]
    reps=[]
    for value in rank.index:
        s=json.loads(value)
        if s.get('kind')=='lstm' and s['representation'] not in reps:reps.append(s['representation'])
        if len(reps)==2:break
    if not reps:raise ValueError('No hay candidatos E1 LP completos en validación.')
    return reps

def run_grid(data,experiment,h,k,specs):
    specs=[apply_overrides(s) for s in specs]
    specs=[s for s in specs if s.get('enabled',True) and not (s.get('loss')=='ord' and k!=3)]
    # Baselines primero, luego REF/A/G/E/B/C/D/F. Sin producto cartesiano entre ejes.
    folds=list(range(SPLITS['folds']))+['outer']
    for fold in folds:
        for spec in specs:
            results=[run_job(data,spec,h,k,seed,fold,experiment) for seed in CAMPAIGN_SEEDS]
            soft_vote(data,spec,h,k,fold,experiment,results)
    allowed=[s for s in specs if s['kind']=='lstm']
    winners=rank_specs(data,experiment,h,k,allowed)
    freeze=CHECKPOINTS/f'winners_{experiment}_{data["part"]["n_seconds"]}_{data["part"]["partition"]}_{data["family"]}_{h}_{k}.pt'
    if freeze.exists():winners=torch.load(freeze,map_location='cpu',weights_only=False)
    else:atomic_save(freeze,winners)
    h_specs=[]
    if experiment=='E2':
        for winner in winners:
            for kind,enabled in [('stk',ENSEMBLE_ENABLED['stacking']),('emb',ENSEMBLE_ENABLED['embeddings_xgb'])]:
                if not enabled:continue
                results=[]
                for seed in CAMPAIGN_SEEDS:
                    spec,result=run_ensemble(data,winner,h,k,seed,kind);results.append(result)
                h_specs.append((spec,winner,kind));soft_vote(data,spec,h,k,'outer',experiment,results)
    # Ganadores finales incluyendo H: congelados ANTES de tocar test/wf.
    final_allowed=allowed+[s for s,_,_ in h_specs]
    final_winners=rank_specs(data,experiment,h,k,final_allowed)
    final_freeze=freeze.with_name('final_'+freeze.name)
    if final_freeze.exists():final_winners=torch.load(final_freeze,map_location='cpu',weights_only=False)
    else:atomic_save(final_freeze,final_winners)
    if RUN['final_holdouts']:
        for spec in specs:
            evals=['test']+(['wf'] if spec in final_winners or spec['kind'] in ['majority','persistence','logit','xgb'] else [])
            results=[run_job(data,spec,h,k,seed,'outer',experiment,evals) for seed in CAMPAIGN_SEEDS]
            soft_vote(data,spec,h,k,'outer',experiment,results)
        for spec,base,kind in h_specs:
            evals=['test']+(['wf'] if spec in final_winners else [])
            results=[run_ensemble(data,base,h,k,seed,kind,evals)[1] for seed in CAMPAIGN_SEEDS]
            soft_vote(data,spec,h,k,'outer',experiment,results)

def experiment_plan():
    rows=[]
    for size in SIZES:
        if not SIZE_ENABLED.get(size['n'],False):continue
        for exp in ['E1','E2']:
            if not size[exp.lower()] or not RUN['experiment1' if exp=='E1' else 'experiment2']:continue
            specs=model_specs_e1() if exp=='E1' else model_specs_e2()
            reps=2 if size['name']=='muy_lp' and exp=='E2' else 1
            count=sum(reps*len([s for s in specs if apply_overrides(s).get('enabled',True) and (s['loss']!='ord' or k==3)])+len(baseline_specs()) for k in CLASSES if CLASS_ENABLED.get(k,False))
            fits=count*sum(HORIZON_ENABLED.get(h,False) for h in HORIZONS)*sum(FAMILY_ENABLED.get(f,False) for f in FAMILIES)*len(SEEDS)*size['partitions']*(SPLITS['folds']+1)
            rows.append(dict(experimento=exp,n_segundos=size['n'],dias=size['n']/86400,
                particiones=size['partitions'],ajustes_base_estimados=fits))
    return pd.DataFrame(rows)

def run_all():
    if not any(RUN.values()):print('Switches apagados.');return
    start_campaign()
    with FileLock(str(OUT/'checkpoints'/'campaign.lock'),timeout=0):
        try:_run_campaign()
        finally:flush_masters(force=True)

def _run_campaign():
    if TRAIN['require_gpu'] and not torch.cuda.is_available():raise RuntimeError('Activá GPU antes de entrenar.')
    bars,bounds=prepare_source();print(experiment_plan().to_string(index=False))
    for size in SIZES:
        if not SIZE_ENABLED.get(size['n'],False):continue
        experiments=[e for e in ['E1','E2'] if size[e.lower()] and RUN['experiment1' if e=='E1' else 'experiment2']]
        if not experiments:continue
        for part in choose_partitions(bounds,size):
            frame=read_segment(bars,part)
            for family in FAMILIES:
                if not FAMILY_ENABLED.get(family,False):continue
                folder=CHECKPOINTS/'features'/f'n{size["n"]}_p{part["partition"]}_{family}'
                data=build_features(frame,part,family,folder)
                for exp in experiments:
                    for h in HORIZONS:
                        if not HORIZON_ENABLED.get(h,False):continue
                        for k in CLASSES:
                            if not CLASS_ENABLED.get(k,False):continue
                            if exp=='E1':specs=baseline_specs()+model_specs_e1()
                            else:
                                reps=reference_e1_winners(family,h,k) if size['name']=='muy_lp' else ['zm']
                                specs=baseline_specs()+[s for rep in reps for s in model_specs_e2(rep)]
                            run_grid(data,exp,h,k,specs)
                del data;gc.collect()
            del frame;gc.collect()
    print('Finalizado. Tablas maestras y matrices:',OUT)

# %%
display(experiment_plan())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO DISPONIBLE")
print("Semillas fijas:", SEEDS, "| nuevas semillas:", NEW_RANDOM_SEEDS)
print("E1:", RUN["experiment1"], "| E2:", RUN["experiment2"])

# %%
run_all()

# %%
from IPython.display import display, Image
RESULTS_TO_READ = globals().get('OUT', ROOT)  # Cambiar a una campaña previa si corresponde.
for size in SIZES:
    file = Path(RESULTS_TO_READ) / f'tabla_maestra_n{size["n"]}.{OUTPUT_CFG["master_format"]}'
    if file.exists():
        table = pd.read_parquet(file) if file.suffix == '.parquet' else pd.read_csv(file)
        print(file.name, '| filas:', len(table))
        display(table)
# Para ver una matriz, copiar un nombre de la columna confusion_png:
MATRIZ_A_VER = ''
if MATRIZ_A_VER:
    display(Image(filename=str(Path(RESULTS_TO_READ) / MATRIZ_A_VER)))

