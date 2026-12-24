from etapas import *
def table(headers,lines):
    def cell(x):
        if pd.isna(x):return '—'
        if isinstance(x,(float,np.floating)):return f'{x:.4f}'.replace('.',',')
        return str(x)
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+['| '+' | '.join(map(cell,row))+' |' for row in lines])
def corr_table():
    top=pd.read_csv(BASE/'ranking_etapa_1.csv').head(15)
    m=len(data()[2]['val'])
    cols=[np.hstack([np.load(CACHE/(k+'.npz'))[key][:m] for _,_,key in TASK]) for k in top.kernels]
    x=np.stack(cols,axis=2)
    x-=x.mean(axis=0,keepdims=True)
    x/=np.maximum(x.std(axis=0,keepdims=True),1e-10)
    R=np.corrcoef(x.reshape(-1,len(cols)).T)
    z=pd.DataFrame([(top.kernels.iloc[i],top.kernels.iloc[j],R[i,j]) for i,j in itertools.combinations(range(len(cols)),2)],columns=['kernel_a','kernel_b','correlacion']).sort_values('correlacion',ascending=False)
    z.to_csv(BASE/'redundancia.csv',index=False)
    return z
def report():
    z=pd.read_csv(MASTER)
    reg=pd.read_csv(REG)
    v=z[(z.split=='val')&(z.etapa>0)]
    t=z[z.split=='test']
    wf=pd.read_csv(BASE/'veredicto_wf.csv').merge(pd.read_csv(BASE/'finalistas.csv'),on=['id_experimento','h','clases','grupo'])
    preds=pd.read_parquet(BASE/'walk_forward'/'predicciones_wf.parquet')
    rng=np.random.default_rng(42)
    boot=[];checks=[];scores=[];groups=[];dev=[]
    for h,c,key in TASK:
        a=wf[(wf.h==h)&(wf.clases==c)]
        sel=a[a.ganador_knn==1].iloc[0]
        ctl=a[a.grupo=='control'].iloc[0]
        solo=a[a.grupo=='individual'].iloc[0]
        comp=a[a.grupo=='compuesto'].iloc[0]
        def test(e):return t[(t.h==h)&(t.clases==c)&(t.id_experimento==e.id_experimento)].iloc[0]
        b=test(sel)
        scores.append([h,c,sel.id_experimento,b.macro_f1,sel.macro_f1,sel.balanced_acc,sel.recall_baja,sel.recall_neutral,sel.recall_sube,sel.recall])
        groups.append([h,c,solo.id_experimento,comp.id_experimento,solo.log_loss_val-comp.log_loss_val,test(solo).log_loss-test(comp).log_loss,solo.log_loss-comp.log_loss,comp.macro_f1-solo.macro_f1])
        def ll(e):
            f=preds[(preds.h==h)&(preds.clases==c)&(preds.id_experimento==e.id_experimento)&(preds.y>=0)].sort_values('t_utc_ms')
            data=f[['p_baja','p_sube'] if c==2 else ['p_baja','p_neutral','p_sube']].to_numpy()
            return pd.Series(-np.log(np.clip(data[np.arange(len(f)),f.y.to_numpy(int)],1e-15,1)),index=f.t_utc_ms)
        for l,r,tag in [(ctl,sel,'control_vs_knn'),(solo,comp,'individual_vs_compuesto')]:
            dif=ll(l)-ll(r)
            assert dif.notna().all()
            days=dif.groupby(dif.index//86400000).agg(['sum','size'])
            idx=rng.integers(0,len(days),(2000,len(days)))
            vals=days['sum'].to_numpy()[idx].sum(1)/days['size'].to_numpy()[idx].sum(1)
            low,high=np.quantile(vals,[.025,.975])
            boot.append(dict(h=h,clases=c,contraste=tag,referencia=l.id_experimento,candidato=r.id_experimento,ganancia=dif.mean(),inferior=low,superior=high,dias=len(days)))
            if tag=='control_vs_knn':
                checks.append([h,c,ctl.kernels,ctl.log_loss,sel.log_loss,dif.mean(),low,high,sel.log_loss_exacto])
        pair=z[(z.h==h)&(z.clases==c)&(z.split=='wf_bloque')].pivot(index='fold',columns='id_experimento',values='log_loss')
        d=pair[solo.id_experimento]-pair[comp.id_experimento]
        dev.append([h,c,*list(d),d.mean(),d.std(),int((d>0).sum())])
    save(BASE/'incertidumbre_wf.csv',boot)
    r=rank(v)
    r.to_csv(BASE/'ranking_global.csv',index=False)
    cor=corr_table()
    counts=reg.groupby('etapa').size()
    n=len(reg)-counts[0]
    ngrid=int((reg.forma.isin(['solo','concat','suma'])).sum())*288
    F=wf[wf.ganador_knn==1]
    topA=pd.read_csv(BASE/'ranking_etapa_1.csv')
    bootdf=pd.DataFrame(boot)
    stronger=sum(x[6]>0 for x in groups)
    significant=sum(row['inferior']>0 and row['contraste']=='control_vs_knn' for row in boot)
    mejor=sum(x[5]>0 for x in checks)
    msg=[f'''# Dirección de BTCUSDT con vecinos históricos

## Decisión

Los finalistas KNN alcanzaron un macro F1 de {F.macro_f1.min():.3f} a {F.macro_f1.max():.3f} en el último 5 % de la serie. El menor recall entre clases estuvo entre {F.recall.min():.3f} y {F.recall.max():.3f}. Ninguna de las seis tareas demostró el 88 % conjunto. Los niveles de aceptación del proyecto siguen sin especificar.

El KNN elegido en validación redujo la log-loss del control en {mejor} de seis tareas finales. El límite inferior del intervalo exploratorio fue positivo en {significant} de seis. Los compuestos superaron al individual en {stronger} de seis por log-loss final. Una mejor probabilidad media puede coexistir con pocas detecciones de subidas o bajadas. La tabla de recall permite ver ese problema directamente.

Recomiendo limitar el siguiente paso a una ablación controlada entre logit y prototipos sobre las mismas representaciones y con un periodo nuevo. Estos resultados no justifican escalar directamente a la red completa. En tres clases conviene examinar por separado la detección de movimiento y la dirección condicional, manteniendo el dictamen final de tres clases sin cambiar el umbral.

## Resultados de los KNN elegidos antes del periodo final

Cada fila es una tarea distinta. El ID se eligió por log-loss de validación y después Brier. F1 prueba corresponde al 15 % de test. Las demás métricas corresponden al 5 % final con tres actualizaciones cronológicas. El guion indica que la clase no existe.''',
    table(['Min','Clases','ID','F1 prueba','F1 final','Acc. bal.','R baja','R neutral','R sube','R mín.'],scores),
    '''## Comparación con los controles

Una ganancia positiva indica menor log-loss que la referencia. Los intervalos del 95 % usan 2.000 remuestreos pareados de días UTC observados, semilla 42. Son descriptivos, sin corrección por búsqueda múltiple. La última columna recalcula los vecinos exhaustivamente en el mismo periodo con los ajustes ya congelados.''',
    table(['Min','Clases','Control','LL control','LL KNN','Ganancia','Inf.','Sup.','LL exacta'],checks),
    '''## Aporte de combinar

Se comparan el individual y el compuesto elegidos por separado en validación. Las diferencias positivas favorecen al compuesto. Los cambios de F1 se expresan en unidades de la métrica.''',
    table(['Min','Clases','Simple','Combinado','Δ LL val','Δ LL test','Δ LL final','Δ F1 final'],groups),
    'La estabilidad se midió entre tres bloques sucesivos del periodo final. El promedio de los tres cambios es descriptivo. La comparación anterior usa todos los casos conjuntamente.',
    table(['Min','Clases','Δ LL 1','Δ LL 2','Δ LL 3','Media','Desvío','Victorias'],dev),
    '''## Familias y redundancia

Los cinco individuales mejor ordenados se muestran abajo. N identifica la normal, H la historia de siete días y D el día anterior móvil. El fichero 01_kernels.csv detalla las variables. Para aislar el valor de los tokens KS, las variantes foto, sinKS y sinRV mantienen el resto de su ventana.''',
    ranked_table(topA.head(5)),
    'Estas parejas de individuales dieron las probabilidades más correlacionadas entre los 15 primeros en validación. Se estandarizó cada columna de probabilidad antes de apilar las tareas. La correlación mide similitud de predicción, no demuestra equivalencia.',
    table(['Kernel A','Kernel B','Correlación'],cor.head(5).values.tolist()),
    '## Top 20 global de KNN',
    'El orden resume rangos de validación para orientar la exploración. No se usa para declarar el cumplimiento del objetivo.',
    ranked_table(r.head(20))]
    for h in H:
        msg.append(f'## Diez primeros a {h} minutos por esquema')
        for c in [2,3]:
            a=v[(v.h==h)&(v.clases==c)].sort_values(['log_loss','brier','id_experimento']).head(10)
            msg.append(f'### {c} clases')
            msg.append(table(['ID','Método','Kernels','LL val','LL test','F1 test','Acc. bal. test','R mín. test'],[[row.id_experimento,row.forma_combinacion,row.kernels,row.log_loss,test(row).log_loss,test(row).macro_f1,test(row).balanced_acc,test(row).recall] for row in a.itertuples()]))
    msg+=['## Ejecución y límites',f'Se completaron {n} experimentos KNN y {counts[0]} controles. Hubo {sum(reg.estado=="error")} fallos finales. Durante el registro, Windows bloqueó temporalmente EXP_0198 y EXP_0275. Se verificaron sus archivos y sus doce filas antes de restaurar el estado. El control logit alcanzó el máximo de 250 iteraciones en tres ajustes iniciales. Se conservan las estimaciones obtenidas y el aviso en el log.',
    table(['Etapa','Experimentos'],[[s,int(i)] for s,i in counts.items()]),
    f'Las grillas contienen {ngrid:,} puntuaciones de validación. Los promedios usan las probabilidades de sus integrantes sin una nueva búsqueda de k. La tabla maestra conserva {len(z):,} filas, con los tres cortes de desarrollo de los 30 mejores por etapa y los finalistas. El ranking de cada etapa usa únicamente validación. La robustez de las familias preseleccionadas se interpreta de forma condicional.',
    'La entrada fue una descarga íntegra verificada por MD5 contra [Drive](https://drive.google.com/file/d/1HrM7Q7QMCcF8gYFuhNdkr583a9ABoubd/view). Se procesaron todos los segundos y se hicieron consultas cada media hora. Los resultados no permiten inferir cómo rendiría una consulta por segundo. Los resúmenes de clase se calcularon por adelantado como pide el diseño. El 5 % final no intervino en la selección.',
    'Para más de seis dimensiones se preseleccionaron 320 vecinos por las cuatro componentes principales calculadas en entrenamiento. Se reordenaron en la representación completa. En la suma se usó también una lista de 320. En validación se auditó la fracción de vecinos dentro de la distancia exacta al vecino 200. El archivo veredicto_wf.csv incluye el contraste exacto para cada finalista, sin usarlo para sustituir la elección previa.',
    'Los tripletes y extensiones entran solo tras cerrar la etapa anterior. La condición de avance exige una mejora en los tres horizontes del mismo esquema frente a al menos un subconjunto destacado con el mismo método, más dos victorias en tres cortes por horizonte. Las comparaciones están en continuidad_N.csv.']
    for s in range(1,int(counts.index.max())+1):
        msg.append(f"**Etapa {s}.** "+(BASE/f'resumen_etapa_{s}.md').read_text(encoding='utf8').split('\n\n')[2])
    text='\n\n'.join(msg)+'\n'
    ten=preds.query("grupo=='compuesto' and h==10 and clases==3")
    down=ten[ten.y==0];up=ten[ten.y==2]
    interpretation=f"""El mejor macro F1 binario fue {F.query('clases==2').macro_f1.max():.2%}. A 10 minutos, el modelo de tres clases detectó {sum(down.pred==0)} de {len(down)} bajadas y {sum(up.pred==2)} de {len(up)} subidas. Su tendencia a predecir neutral explica el bajo recall de las dos direcciones.

Los compuestos redujeron la log-loss frente al individual elegido en las seis tareas, pero solo mejoraron el macro F1 en binario a 10 y 30 minutos. Los intervalos por días para la reducción de log-loss frente al individual excluyeron cero a 10 y 30 minutos en ambos esquemas. A 15 minutos los dos intervalos incluyeron cero. Frente al mejor control de validación, los seis intervalos incluyeron cero. No hay evidencia clara de una ventaja sobre esos controles.

Los seis ganadores promedian probabilidades e incluyen ksN30-en, que mide divergencias de la distribución de retornos de 30 minutos frente a una normal por tercil y signo. En cambio, foto30-ez y sinRV30-ez dieron probabilidades muy parecidas en validación (correlación {cor.iloc[0].correlacion:.3f}). Para una prueba de atribución conviene retirar ksN30-en del promedio y comparar en datos nuevos. La frecuencia con que aparece no demuestra por sí sola su contribución marginal.

La búsqueda exhaustiva en los finalistas cambió entre {F.query('clases==2').cambio_decision.min():.1%} y {F.query('clases==2').cambio_decision.max():.1%} de las decisiones binarias. Aun así, su mayor macro F1 binario fue {F.query('clases==2').macro_f1_exacto.max():.2%}. La preselección de vecinos afecta decisiones individuales y no explica por sí sola la distancia al objetivo."""
    import re
    interpretation=re.sub(r"(?<=\d)\.(?=\d)",",",interpretation)
    text=text[:text.index('El KNN elegido en validación')]+interpretation+'\n\n'+text[text.index('Recomiendo limitar'):]
    text=text.replace('135,648','135.648').replace('10,476','10.476').replace('en tres ajustes iniciales.', 'en tres ajustes iniciales y en tres ajustes de cada actualización final. La comparación con logit está sujeta a este límite de convergencia.')
    text=re.sub(r'(?<![\d.])0\.(\d{3})(?!\d)',r'0,\1',text)
    text=re.sub(r'(?<=\d)%',' %',text)
    text=text.replace('El menor recall entre clases estuvo entre','El recall mínimo por clase varió entre')
    text=text.replace('En cambio, foto30-ez','Los kernels foto30-ez')
    (BASE/'INFORME_FINAL.md').write_text(text,encoding='utf8')
    print(n,ngrid,len(z))
if __name__=='__main__':report()
