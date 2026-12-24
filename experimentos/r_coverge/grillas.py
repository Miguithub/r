"""Inventario completo de hiperparámetros de validación sin consultar test."""
from campana import *
if __name__=='__main__':
    r=pd.read_csv(REG)
    z=[]
    for e in r[r.forma.isin(['solo','suma','concat'])].itertuples():
        f=BASE/e.ruta_carpeta
        x=pd.read_csv(f/'grilla_val.csv',converters={'log_loss':float,'brier':float,'bw':float})
        x.insert(0,'id_experimento',e.id_experimento)
        x.insert(1,'etapa',e.etapa)
        x.insert(2,'kernels',e.kernels)
        x.insert(3,'metodo',e.forma)
        x['seleccionado']=False
        p=json.loads((f/'config.json').read_text())['parametros']
        for h,c,k in TASK:
            part=x[(x.h==h)&(x.clases==c)].sort_values(['log_loss','brier'])
            a=part.iloc[0];s=p[k]
            assert a.k==s['k'] and a.ponderacion==s['ponderacion'] and a.bw==s['bw'] and a.log_loss==s['log_loss']
            x.loc[part.index[0],'seleccionado']=True
        z.append(x)
    df=pd.concat(z,ignore_index=True)
    assert len(df)==len(z)*288 and df.seleccionado.sum()==len(z)*6
    df.to_csv(BASE/'GRILLA_VALIDACION.csv.gz',index=False,compression='gzip')
    print(len(df),df.seleccionado.sum(),flush=True)
