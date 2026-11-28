# Ejecución manual ID/EDA

Ejecutar manualmente de arriba hacia abajo. Orden: **01 → los seis 02 (en cualquier orden, uno a la vez) → 03**.

Cada resultado se escribe en Drive al terminar; los checkpoints confirman ventanas de P3, ajustes y réplicas bootstrap P5, meses/segmentos P6, días Fourier, bloques rolling y pares de dependencias. Tras un corte, volver a ejecutar el mismo notebook desde arriba. Se reutiliza lo confirmado; el cálculo que estaba en curso debe repetirse. Los temporales de DuckDB están en disco local, nunca en Drive. El montaje de Drive debe permanecer conectado: un fallo de escritura detiene el cálculo, no confirma el resultado.

El motor tiene una copia de respaldo verificada por SHA-256. Eso recupera el **código**, no la memoria del kernel: los cálculos se recuperan desde Parquet, CSV y checkpoints. No ejecutar dos copias del mismo notebook simultáneamente. No cambiar la configuración de 01 durante una ejecución: una preparación nueva invalida compatibilidad con 02 anteriores.

Resultados en celdas y archivos CSV/PNG/Parquet; al recuperar checkpoints se muestran enlaces a los archivos existentes. Las matrices incluyen CSV completo y mosaicos PNG. LMI significa MI con rezagos (1,5,10,30,60,90,300 segundos). CMI condiciona en r1(t−1). Calibración primer 60%, evaluación posterior y embargo 300 s; objetivos solo etiquetas. Huecos segmentados, sin imputación, escalas y selección de ventanas fijadas con calibración. El análisis histórico y Fourier son retrospectivos. Revisar estados «no alcanzado», «insuficiente» y convergencia: no se inventan resultados.

La separación reduce la RAM si se ejecuta **un 02 a la vez** y evita repetir preparación. No garantiza menos tiempo de cómputo estadístico; las matrices globales entre familias siguen creciendo con el número de features. No se ejecutó aquí el dataset completo.

### Protocolos conservados
P1: momentos, moda, ceros, sobredispersión en conteos, histograma/KDE/FDA, ACF larga y PACF 15/60/600/1000; varianza de sd/media/mediana rolling para n seleccionados.
P2: asinh para retornos; asinh y log1p en volúmenes/conteos, escalas históricas descriptivas y escalas congeladas de calibración.
P3: JS/KS/KDE, grilla 30…86400 s, 24 ventanas disjuntas y umbrales .5/.7/.8/.9/.99/.999; n mínimos o estado no alcanzado.
P4: z clásico, MAD exacta, RIC92 con ventanas hasta t−1, sin rellenar escalas cero.
P5: exceso medio, GPD, sensibilidad q90/95/97.5, bootstrap por bloques, IC y probabilidades de saltos, colas correspondientes a cada serie.
P6: GARCH(1,1)-t en series estacionarias por mes/segmento, persistencia, vida media, diagnóstico de residuos y ADF.
Close: r1/r5/r10/r60/r90, bandas universales y grupos por signo neto, Fourier Mancino 2022 para 5/10/60/90 s.
Volúmenes: dlv, momentum EMA e intensidad; quote usa la reducción P1/P3 prevista si Spearman > .98 y conserva precio medio/distancia/flag sin volumen.
Trades: tamaño medio por trade y barra vacía. Takers: imb, imb_s, dimb, intensidad y correlación con volumen; ventas valida identidad y aplica la reducción prevista y comparación de colas compra/venta.
Dependencias: Pearson, Spearman, MI, CMI, LMI contra targets y dentro de cada familia. El último 02 que se completa guarda además las relaciones cruzadas entre familias desde las muestras existentes, en su propia carpeta. Si se corta en esa fase, reejecutar ese mismo 02. El 03 solo reúne y muestra archivos ya calculados.

Motor SHA-256: db3fe0cb6436c14ec3240caf43f5fd7e3b3a8d726c2b6c2bfa03d64ead8842de
