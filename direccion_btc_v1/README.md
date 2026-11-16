# BTC · Dirección del retorno a 5, 10 y 15 segundos

[Notebook versionado](./direccion_btc.ipynb) · [Abrir la edición en Colab](https://colab.research.google.com/drive/1XlxHlB3wfhFlrvoJwXKAx3lZS86KzWV3)

## Pregunta experimental

¿Agregar a un clasificador el pronóstico de log-volatilidad wavelet acumulada mejora su probabilidad asignada a la dirección observada? Cada comparación mantiene el modelo, los orígenes elegibles, el horizonte, las reglas de etiquetado, la batería, la familia Fourier, la semilla y el fold. El indicador `vol` identifica el único cambio dentro del par. El notebook se publica sin ejecución. Las métricas y el soporte efectivo se generan en Colab.

## Datos y reloj

La ruta predeterminada es `/content/drive/MyDrive/Neural/BTC/LSTM+/BTC_1s_2023_2025.parquet`. Se puede sustituir mediante `BTC_PARQUET_PATH`. `COL`, `RAW` y `TIME_UNIT` controlan nombres y unidades. La fecha representa el segundo del cierre observable. Si la fuente etiqueta el inicio de la vela, hay que convertirlo al instante de disponibilidad antes de interpretar los orígenes. Se comprueban segundos enteros y duplicados.

Los orígenes son los cierres a los segundos UTC 09, 19, 29, 39, 49 y 59. El resultado es ln(P[t+h]/P[t]) con los dos cierres de un segundo exactos. Un extremo faltante deja el ejemplo sin etiqueta. La cuadrícula de decisión se mantiene en diez segundos incluso para h=5 y h=15.

## Definiciones de clase

| Diseño | Clases | Fronteras disponibles en t |
|---|---:|---|
| Banda fija | 3 | −0.01 y +0.01, ambos extremos incluidos en el centro |
| Terciles | 3 | Cuantiles 1/3 y 2/3 en 10 min, 6 h, 30 h, 7 d, 15 d o historia expansiva |
| Terciles alternativos | 3 | Los mismos cuantiles en 17 min, 45 min o 30 h |
| Quintiles | 5 | Cuantiles 20, 40, 60 y 80% en cada uno de los seis contextos principales |
| Colas 3% | 5 | Q03, −0.01, +0.01, Q97 |
| Colas 6% | 5 | Q06, −0.01, +0.01, Q94 |

Cada fila y contexto es una corrida independiente. La repetición de terciles de 30 h es intencional y representa la misma definición en dos familias de etiquetas. Los extremos usan la historia expansiva por defecto, editable en `TAIL_CONTEXT`; los porcentajes son por cola. El ancho 0.01 se expresa en log-retorno, aproximadamente 1% de movimiento por lado. Si la intención es aproximadamente 0.01%, el parámetro correspondiente es 0.0001.

Las distribuciones usan retornos del mismo horizonte ya observables al origen, con un mínimo de 30 observaciones. Se excluyen cortes empatados o desordenados. Por ejemplo, si Q97 cae dentro de la banda fija, ese origen carece de partición válida de cinco clases. Si alguna partición queda vacía, el registro de omisiones explica la combinación. Un tercil alto puede contener retornos negativos cuando la distribución está desplazada. Para estudiar el signo económico estricto, interpretar primero las familias con banda fija y revisar el soporte lateral.

## Variables y memoria

La línea base usa retornos firmados, distancia del log-precio a la media del último minuto, retorno del último minuto, RV, lags, filtros de volumen y RV, calendario UTC, detalles y aproximación db4 causales, energías y el descriptor Fourier del último bloque completo de seis horas. Las familias 1s y 10s diferencian la resolución de los incrementos para Fourier. El diccionario `BASE_DICT` describe las columnas.

La línea BTC reconstruye las velas de cinco minutos a partir del mismo parquet. Preserva los parámetros de la fuente de ingeniería (ventana de 288 velas, mínimo 72 y span 72), así como las fórmulas causales de actividad, flujos, absorción, liquidez, presión y estrés. Al cerrar cada barra de diez segundos se utiliza la última vela de cinco minutos cerrada. `BTC_DICT` documenta las entradas y las variables derivadas. El AR añade sus retardos de retorno, la memoria usa sus claves Fourier y las variantes con volatilidad comparten la primera etapa. Estas entradas forman parte de la arquitectura en ambas baterías.

La referencia de variables utiliza participaciones sistémicas. Se excluyen `BTC_yp`, `BTC__delta_yp` y `BTC__Arel` por depender de YS o SYS_trades. Si faltan volumen cotizado, número de trades, compras taker u OHLC, las derivadas correspondientes quedan ausentes. Los alias se editan en `RAW`. El notebook calcula correlogramas Pearson y Spearman sobre entrenamiento antes de seleccionar columnas, guarda CSV y PNG, y descarta constantes, columnas vacías y copias exactas con igual máscara de faltantes. La igualdad de turnover por trade y cierre por volumen se comprueba en cada fold. Una correlación alta puede corresponder a magnitudes con distintas unidades.

[Notebook de referencia](https://colab.research.google.com/drive/1MF9enVv4tK-V8iIJsZrdcaPLnKbRS0iy) · [Ingeniería de datos y fórmulas originales](https://colab.research.google.com/drive/1vAiGX65Ql12HIphpr4Q5Ip9Ud1GuTvfH)

## Cadena de volatilidad

El regresor XGBoost aprende 0.5 × log(max(suma de energías de detalle futuras, piso)). A 10 s entra una barra futura en esa suma; a 20 s entran dos. Las energías futuras son etiquetas de ajuste. La entrada del clasificador es el pronóstico generado con los datos conocidos en t. Para h=5 y h=10 se utiliza vol10; para h=15 entran vol10 y vol20. Un horizonte del regresor mayor que el del clasificador es admisible porque ambos pronósticos se emiten en t.

El entrenamiento exterior se divide en cuatro bloques OOF cronológicos. El primer bloque usa historia previa al entrenamiento exterior. Cada bloque emplea un regresor entrenado con etiquetas que vencieron antes de su frontera. Validación, test y walk-forward usan el regresor ajustado únicamente en el entrenamiento exterior. La entrada está en escala logarítmica y el experimento no presupone una cobertura del 95%.

## Experimentos

| Modelo | Funcionamiento y controles |
|---|---|
| XGBoost | Clasificación probabilística con árboles de profundidad 6, 400 rondas, tasa 0.05 y muestreo de filas/columnas de 0.9. Con volatilidad forma la cadena regresor → clasificador. |
| mem_cruzada | LSTM de 48 pasos y 48 unidades. Recupera hasta 8 regímenes de 256 candidatos a partir de descriptivos Fourier. El valor histórico es una distribución one-hot. Combina atención cruzada, penalización por antigüedad, media histórica global y compuerta. El banco se limita al tramo de ajuste y únicamente recupera episodios maduros anteriores a la secuencia consultada. |
| LSTM | Mismo encoder temporal sin recuperación de regímenes. AdamW, lr 0.001, batch 128, dropout 0.1, clipping 1, hasta 12 épocas y paciencia 3 según log loss de validación. |
| Logística en dos etapas | Estima primero la probabilidad de salir de la clase central y luego la distribución condicional entre los lados. En cinco clases la segunda etapa distingue también las intensidades. |
| Histórico condicionado | Busca hasta 64 orígenes históricos cercanos. Los retornos realizados posteriores reciben pesos por distancia y se clasifican con las fronteras del origen consultado. Con draws=0 integra exactamente esos pesos. Un valor positivo sortea de la distribución empírica. |
| AR-BIC | Regresión directa del retorno futuro con órdenes 1, 2, 5 y 10 sobre una muestra común. Elige por BIC y traslada la distribución empírica de residuos a los cortes de hoy. Con explicativas adicionales es un ARX directo. |
| Logística ordinal por umbrales | Experimento propuesto. Estima una logística para superar cada corte. Un mínimo acumulado asegura probabilidades de excedencia decrecientes. Las diferencias entre excedencias producen tres o cinco probabilidades. Permite estudiar si la volatilidad aporta especialmente en los extremos. |

## Protocolo, resultados y lectura

Se eligen tres semillas distintas a partir de un generador fijo y se reutilizan en todos los pares. Hay tres walk-forwards diarios. Cada fold usa treinta días de entrenamiento, dos de validación, uno de test y uno de evaluación walk-forward. Se purgan ejemplos cuyos extremos alcanzan la partición siguiente. Los folds avanzan un día y comparten historia; el test de un fold puede coincidir con el walk-forward de otro. El banco de ajuste de cada clasificador usa hasta 12 000 orígenes espaciados. El escalado usa medianas e IQR de entrenamiento. Los modelos deterministas pueden repetir resultados entre semillas.

En `ROOT/r2/resultados direccion BTC v1` se escriben:

- `tablas/train.csv`, `val.csv`, `test.csv` y `walkforward.csv` con accuracy, balanced accuracy, macro-F1, log loss, Brier multiclase y métricas condicionales de lado. La evaluación train está acotada a los orígenes de ajuste; el histórico omite minibloques iniciales sin banco pasado.
- `detalle/<familia>/h<h>/wf<fold>/seed_<semilla>.parquet` con una fila por clase real y corrida. Las columnas pred_0…pred_4 forman la matriz de confusión. Se incluyen precisión, recall, F1 y soporte por clase.
- `comparaciones/` con diferencias con-vol menos sin-vol sobre test y walk-forward. Para log loss y Brier una diferencia negativa favorece agregar el pronóstico. Para macro-F1 y balanced accuracy interesa una diferencia positiva.
- `auditoria/` con exclusiones y correlogramas de la batería BTC, `tablas/omitidas.csv` con combinaciones sin soporte y dos diccionarios CSV.

NSE/R², RMSE y MAE comparan el índice ordinal observado con la esperanza del índice. Durbin–Watson usa errores ordinales y diferencias entre orígenes consecutivos. QLIKE necesita una varianza positiva como objetivo. El error relativo sobre índices depende de la numeración arbitraria de clases. Ambos quedan fuera de esta comparación direccional. Balanced accuracy promedia el recall de clases presentes; macro-F1 incluye todas las clases definidas con cero para las ausentes. Para separar dirección y actividad, mirar `side_acc`, `side_log_loss` y `side_n` en observaciones fuera del centro, junto con la matriz. En terciles y quintiles “lado” significa lado de la distribución contextual.

## Ejecución y recursos

Ejecutar las celdas en orden en Colab con acceso al parquet. La primera monta Drive y la última aplica el control maestro. `MASTER` controla caché, ajuste, GPU, familias, horizontes y variantes; `SWITCH` activa cada modelo. Los hiperparámetros se editan en su sección. DuckDB usa cuatro hilos, límite de 8 GB y spill local. Arrow usa cuatro hilos de cómputo y cuatro de entrada/salida. La caché usa matrices mapeadas y bloques de seis horas. Los umbrales históricos se calculan una vez por horizonte/contexto y se reutilizan desde disco local. El límite de DuckDB se aplica a su motor; pandas, Arrow y los modelos también consumen memoria. La batería completa combina miles de ajustes. La duración, el consumo efectivo y los resultados quedan pendientes de la primera ejecución.
