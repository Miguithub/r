from entrega import package
from final_wf import *
if __name__=='__main__':
    sel=pd.read_csv(BASE/'finalistas.csv').query('ganador_knn==1')
    df=pd.read_parquet(WF/'predicciones_wf.parquet')
    a=df.merge(sel[['h','clases','id_experimento']],on=['h','clases','id_experimento'])
    matrices={};rows=[]
    for h,c,key in TASK:
        z=a[(a.h==h)&(a.clases==c)&(a.y>=0)]
        cm=np.bincount(c*z.y+z.pred,minlength=c*c).reshape(c,c)
        matrices[key]=cm
        for i,line in enumerate(cm):
            for j,n in enumerate(line):
                rows.append(dict(id_experimento=z.id_experimento.iloc[0],h=h,clases=c,real=i,predicha=j,n=n))
    save(WF/'confusiones.csv',rows)
    guarda(WF,matrices,'KNN ELEGIDOS EN VALIDACIÓN')
    package(list(WF.iterdir()),'walk_forward')
