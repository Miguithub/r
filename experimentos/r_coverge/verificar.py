import nbformat
from etapas import *

def verify():
    verificar()
    reg=pd.read_csv(REG)
    z=audit(int(reg.etapa.max()))
    allrows=pd.read_csv(MASTER)
    assert allrows.indice.tolist()==list(range(1,1+len(allrows)))
    assert not allrows.duplicated(['id_experimento','h','clases','split','fold','seed']).any()
    assert set(z.h)==set(H) and len(z)==12*len(reg)
    assert len(allrows.query('split=="wf"'))==18
    assert len(allrows.query('split=="wf_bloque"'))==54
    assert len(allrows.query('split=="desarrollo"'))==540*reg.etapa.max()
    count=0
    for e in reg.itertuples():
        folder=BASE/e.ruta_carpeta
        nb=nbformat.read(folder/'notebook.ipynb',as_version=4);nbformat.validate(nb)
        assert len(nb.cells)==2 and all(c.execution_count and c.outputs for c in nb.cells)
        assert MD5 in nb.cells[0].outputs[0].text and e.id_experimento in nb.cells[1].outputs[0].text
        cfg=json.loads((folder/'config.json').read_text())
        assert cfg['md5']==MD5 and cfg['file_id']==ID
        assert pq.ParquetFile(folder/'predicciones.parquet').metadata.num_rows==18860
        if e.forma in ['solo','suma','concat']:
            grid=pd.read_csv(folder/'grilla_val.csv')
            assert len(grid)==288 and not grid.duplicated(['h','clases','k','ponderacion','bw']).any()
            assert set(grid.k)=={1,3,5,10,20,50,100,200}
            count+=len(grid)
        stats=pd.read_csv(folder/'resultados.csv')
        result=z[z.id_experimento==e.id_experimento]
        for col in ['macro_f1','balanced_acc','recall','log_loss','brier','n','h','clases']:
            assert np.allclose(result[col],stats[col])
        if e.Index%40==0:print('Verificado',e.id_experimento,flush=True)
    # Recalcular los finalistas desde los Parquet publicados.
    f=pd.read_parquet(BASE/'walk_forward'/'predicciones_wf.parquet')
    for (eid,h,c),g in f.groupby(['id_experimento','h','clases']):
        g=g.sort_values('t_utc_ms')
        assert g.t_utc_ms.is_unique and len(g)==3143
        p=g[['p_baja','p_sube'] if c==2 else ['p_baja','p_neutral','p_sube']].to_numpy()
        stats,_=metric(g.y.to_numpy(),p)
        row=allrows[(allrows.id_experimento==eid)&(allrows.h==h)&(allrows.clases==c)&(allrows.split=='wf')].iloc[0]
        for k,v in stats.items():
            if v is not None:assert abs(row[k]-v)<1e-10
    dump(BASE/'auditoria_final.json',dict(md5=MD5,notebooks_ejecutados=len(reg),ajustes_grilla=count,experimentos_knn=int((reg.etapa!=0).sum()),controles=int((reg.etapa==0).sum()),filas_maestra=len(allrows),duplicados=0,fallidos=int((reg.estado=='error').sum()),predicciones_recalculadas_wf=18,filas_predicciones_wf=len(f),niveles='pendientes de definición'))
    print('OK',count,len(allrows),flush=True)
if __name__=='__main__':verify()
