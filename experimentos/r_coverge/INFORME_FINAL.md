# Dirección de BTCUSDT con vecinos históricos

## Decisión

Los finalistas KNN alcanzaron un macro F1 de 0,313 a 0,513 en el último 5 % de la serie. El recall mínimo por clase varió entre 0,000 y 0,492. Ninguna de las seis tareas demostró el 88 % conjunto. Los niveles de aceptación del proyecto siguen sin especificar.

El mejor macro F1 binario fue 51,30 %. A 10 minutos, el modelo de tres clases detectó 0 de 239 bajadas y 2 de 220 subidas. Su tendencia a predecir neutral explica el bajo recall de las dos direcciones.

Los compuestos redujeron la log-loss frente al individual elegido en las seis tareas, pero solo mejoraron el macro F1 en binario a 10 y 30 minutos. Los intervalos por días para la reducción de log-loss frente al individual excluyeron cero a 10 y 30 minutos en ambos esquemas. A 15 minutos los dos intervalos incluyeron cero. Frente al mejor control de validación, los seis intervalos incluyeron cero. No hay evidencia clara de una ventaja sobre esos controles.

Los seis ganadores promedian probabilidades e incluyen ksN30-en, que mide divergencias de la distribución de retornos de 30 minutos frente a una normal por tercil y signo. Los kernels foto30-ez y sinRV30-ez dieron probabilidades muy parecidas en validación (correlación 0,982). Para una prueba de atribución conviene retirar ksN30-en del promedio y comparar en datos nuevos. La frecuencia con que aparece no demuestra por sí sola su contribución marginal.

La búsqueda exhaustiva en los finalistas cambió entre 9,8 % y 12,0 % de las decisiones binarias. Aun así, su mayor macro F1 binario fue 51,36 %. La preselección de vecinos afecta decisiones individuales y no explica por sí sola la distancia al objetivo.

Recomiendo limitar el siguiente paso a una ablación controlada entre logit y prototipos sobre las mismas representaciones y con un periodo nuevo. Estos resultados no justifican escalar directamente a la red completa. En tres clases conviene examinar por separado la detección de movimiento y la dirección condicional, manteniendo el dictamen final de tres clases sin cambiar el umbral.

## Resultados de los KNN elegidos antes del periodo final

Cada fila es una tarea distinta. El ID se eligió por log-loss de validación y después Brier. F1 prueba corresponde al 15 % de test. Las demás métricas corresponden al 5 % final con tres actualizaciones cronológicas. El guion indica que la clase no existe.

| Min | Clases | ID | F1 prueba | F1 final | Acc. bal. | R baja | R neutral | R sube | R mín. |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 2 | EXP_0516 | 0,5188 | 0,5130 | 0,5141 | 0,5604 | — | 0,4678 | 0,4678 |
| 10 | 3 | EXP_0567 | 0,3136 | 0,3129 | 0,3360 | 0,0000 | 0,9989 | 0,0091 | 0,0000 |
| 15 | 2 | EXP_0636 | 0,5174 | 0,4982 | 0,4983 | 0,5048 | — | 0,4918 | 0,4918 |
| 15 | 3 | EXP_0630 | 0,3170 | 0,3128 | 0,3397 | 0,0034 | 0,9984 | 0,0174 | 0,0034 |
| 30 | 2 | EXP_0627 | 0,5170 | 0,5106 | 0,5138 | 0,4203 | — | 0,6073 | 0,4203 |
| 30 | 3 | EXP_0585 | 0,3201 | 0,3224 | 0,3543 | 0,0088 | 0,9920 | 0,0621 | 0,0088 |

## Comparación con los controles

Una ganancia positiva indica menor log-loss que la referencia. Los intervalos del 95 % usan 2.000 remuestreos pareados de días UTC observados, semilla 42. Son descriptivos, sin corrección por búsqueda múltiple. La última columna recalcula los vecinos exhaustivamente en el mismo periodo con los ajustes ya congelados.

| Min | Clases | Control | LL control | LL KNN | Ganancia | Inf. | Sup. | LL exacta |
|---|---|---|---|---|---|---|---|---|
| 10 | 2 | protoE | 0,6940 | 0,6927 | 0,0013 | -0,0009 | 0,0035 | 0,6933 |
| 10 | 3 | logit | 0,4742 | 0,4740 | 0,0003 | -0,0038 | 0,0042 | 0,4741 |
| 15 | 2 | protoC | 0,6945 | 0,6948 | -0,0003 | -0,0023 | 0,0018 | 0,6942 |
| 15 | 3 | logit | 0,5637 | 0,5614 | 0,0022 | -0,0020 | 0,0072 | 0,5615 |
| 30 | 2 | logit | 0,6933 | 0,6927 | 0,0006 | -0,0018 | 0,0030 | 0,6924 |
| 30 | 3 | logit | 0,7300 | 0,7282 | 0,0017 | -0,0028 | 0,0065 | 0,7283 |

## Aporte de combinar

Se comparan el individual y el compuesto elegidos por separado en validación. Las diferencias positivas favorecen al compuesto. Los cambios de F1 se expresan en unidades de la métrica.

| Min | Clases | Simple | Combinado | Δ LL val | Δ LL test | Δ LL final | Δ F1 final |
|---|---|---|---|---|---|---|---|
| 10 | 2 | EXP_0094 | EXP_0516 | 0,0020 | 0,0025 | 0,0031 | 0,0115 |
| 10 | 3 | EXP_0110 | EXP_0567 | 0,0042 | 0,0049 | 0,0058 | -0,0114 |
| 15 | 2 | EXP_0091 | EXP_0636 | 0,0019 | 0,0034 | 0,0014 | -0,0031 |
| 15 | 3 | EXP_0123 | EXP_0630 | 0,0033 | 0,0057 | 0,0022 | -0,0085 |
| 30 | 2 | EXP_0060 | EXP_0627 | 0,0018 | 0,0030 | 0,0051 | 0,0250 |
| 30 | 3 | EXP_0094 | EXP_0585 | 0,0037 | 0,0033 | 0,0040 | -0,0047 |

La estabilidad se midió entre tres bloques sucesivos del periodo final. El promedio de los tres cambios es descriptivo. La comparación anterior usa todos los casos conjuntamente.

| Min | Clases | Δ LL 1 | Δ LL 2 | Δ LL 3 | Media | Desvío | Victorias |
|---|---|---|---|---|---|---|---|
| 10 | 2 | 0,0028 | 0,0028 | 0,0037 | 0,0031 | 0,0005 | 3 |
| 10 | 3 | 0,0081 | 0,0045 | 0,0047 | 0,0058 | 0,0020 | 3 |
| 15 | 2 | 0,0023 | 0,0032 | -0,0012 | 0,0014 | 0,0023 | 2 |
| 15 | 3 | 0,0035 | 0,0033 | -0,0002 | 0,0022 | 0,0021 | 2 |
| 30 | 2 | 0,0096 | 0,0014 | 0,0043 | 0,0051 | 0,0041 | 3 |
| 30 | 3 | 0,0016 | 0,0068 | 0,0037 | 0,0040 | 0,0026 | 3 |

## Familias y redundancia

Los cinco individuales mejor ordenados se muestran abajo. N identifica la normal, H la historia de siete días y D el día anterior móvil. El fichero 01_kernels.csv detalla las variables. Para aislar el valor de los tokens KS, las variantes foto, sinKS y sinRV mantienen el resto de su ventana.

| ID | Método | Kernels | Rango medio en validación |
|---|---|---|---:|
| EXP_0094 | solo | ksN30-en | 5.00 |
| EXP_0108 | solo | foto30-ez | 8.17 |
| EXP_0110 | solo | sinKS30-ez | 13.50 |
| EXP_0109 | solo | foto30-cz | 14.33 |
| EXP_0112 | solo | sinRV30-ez | 15.00 |

Estas parejas de individuales dieron las probabilidades más correlacionadas entre los 15 primeros en validación. Se estandarizó cada columna de probabilidad antes de apilar las tareas. La correlación mide similitud de predicción, no demuestra equivalencia.

| Kernel A | Kernel B | Correlación |
|---|---|---|
| foto30-ez | sinRV30-ez | 0,9815 |
| sinKS30-ez | mom30-er | 0,9336 |
| sinKS30-ez | mom30-mz | 0,9164 |
| foto30-ez | foto30-cz | 0,8992 |
| foto30-cz | sinRV30-ez | 0,8979 |

## Top 20 global de KNN

El orden resume rangos de validación para orientar la exploración. No se usa para declarar el cumplimiento del objetivo.

| ID | Método | Kernels | Rango medio en validación |
|---|---|---|---:|
| EXP_0636 | voto | foto10-ez+foto30-cz+ksN10-en+ksN30-en+sinKS30-ez | 6.17 |
| EXP_0627 | voto | foto10-ez+foto30-cz+ksN10-ez+ksN30-en+sinKS30-ez | 7.83 |
| EXP_0579 | voto | foto10-ez+foto30-cz+ksN30-en+sinKS30-ez | 10.83 |
| EXP_0576 | voto | foto10-ez+foto30-ez+ksN30-en+sinKS30-ez | 11.17 |
| EXP_0642 | voto | foto10-ez+foto30-cz+ksN30-en+sinH10-ez+sinKS30-ez | 12.00 |
| EXP_0618 | voto | foto10-ez+foto30-cz+ksN30-en+ksN30-ez+sinKS30-ez | 12.17 |
| EXP_0630 | voto | foto10-ez+foto30-cz+fotoMulti-ez+ksN30-en+sinKS30-ez | 13.50 |
| EXP_0582 | voto | foto10-ez+ksN30-en+sinKS30-ez+sinRV30-ez | 16.83 |
| EXP_0603 | voto | foto10-ez+ksN10-en+ksN30-en+sinKS30-ez | 16.83 |
| EXP_0633 | voto | foto10-ez+foto30-cz+ksN30-en+sinKS30-ez+sinMom30-ez | 17.17 |
| EXP_0621 | voto | foto10-ez+foto30-cz+ksN30-en+sinH30-ez+sinKS30-ez | 17.33 |
| EXP_0594 | voto | foto10-ez+ksN10-ez+ksN30-en+sinKS30-ez | 18.00 |
| EXP_0612 | voto | foto10-ez+foto30-cz+foto30-ez+ksN30-en+sinKS30-ez | 18.17 |
| EXP_0600 | voto | foto10-ez+ksN30-en+sinKS30-ez+sinMom30-ez | 18.33 |
| EXP_0525 | voto | foto10-ez+ksN30-en+sinKS30-ez | 19.17 |
| EXP_0588 | voto | foto10-ez+ksN30-en+sinH30-ez+sinKS30-ez | 19.83 |
| EXP_0597 | voto | foto10-ez+fotoMulti-ez+ksN30-en+sinKS30-ez | 19.83 |
| EXP_0585 | voto | foto10-ez+ksN30-en+ksN30-ez+sinKS30-ez | 20.17 |
| EXP_0615 | voto | foto10-ez+foto30-cz+ksN30-en+sinKS30-ez+sinRV30-ez | 22.83 |
| EXP_0609 | voto | foto10-ez+ksN30-en+sinH10-ez+sinKS30-ez | 23.33 |

## Diez primeros a 10 minutos por esquema

### 2 clases

| ID | Método | Kernels | LL val | LL test | F1 test | Acc. bal. test | R mín. test |
|---|---|---|---|---|---|---|---|
| EXP_0516 | voto | foto10-ez+ksN30-en+mom30-mz | 0,6886 | 0,6927 | 0,5188 | 0,5191 | 0,4919 |
| EXP_0498 | voto | foto10-ez+foto30-ez+ksN30-en | 0,6887 | 0,6926 | 0,5183 | 0,5184 | 0,5051 |
| EXP_0531 | voto | foto10-ez+ksN30-en+sinRV30-ez | 0,6887 | 0,6925 | 0,5176 | 0,5176 | 0,5060 |
| EXP_0495 | voto | foto10-ez+foto30-cz+ksN30-en | 0,6887 | 0,6927 | 0,5146 | 0,5147 | 0,4985 |
| EXP_0168 | voto | foto10-ez+ksN30-en | 0,6888 | 0,6934 | 0,5152 | 0,5157 | 0,4808 |
| EXP_0642 | voto | foto10-ez+foto30-cz+ksN30-en+sinH10-ez+sinKS30-ez | 0,6889 | 0,6924 | 0,5136 | 0,5137 | 0,4959 |
| EXP_0582 | voto | foto10-ez+ksN30-en+sinKS30-ez+sinRV30-ez | 0,6889 | 0,6923 | 0,5185 | 0,5187 | 0,5004 |
| EXP_0576 | voto | foto10-ez+foto30-ez+ksN30-en+sinKS30-ez | 0,6889 | 0,6923 | 0,5187 | 0,5188 | 0,5015 |
| EXP_0522 | voto | foto10-ez+ksN30-en+sinH30-ez | 0,6889 | 0,6935 | 0,5036 | 0,5038 | 0,4842 |
| EXP_0579 | voto | foto10-ez+foto30-cz+ksN30-en+sinKS30-ez | 0,6889 | 0,6923 | 0,5153 | 0,5154 | 0,4981 |

### 3 clases

| ID | Método | Kernels | LL val | LL test | F1 test | Acc. bal. test | R mín. test |
|---|---|---|---|---|---|---|---|
| EXP_0567 | voto | ksN30-en+sinH10-ez+sinKS30-ez | 0,5469 | 0,5608 | 0,3136 | 0,3412 | 0,0011 |
| EXP_0630 | voto | foto10-ez+foto30-cz+fotoMulti-ez+ksN30-en+sinKS30-ez | 0,5472 | 0,5611 | 0,3122 | 0,3405 | 0,0000 |
| EXP_0597 | voto | foto10-ez+fotoMulti-ez+ksN30-en+sinKS30-ez | 0,5473 | 0,5608 | 0,3114 | 0,3401 | 0,0000 |
| EXP_0636 | voto | foto10-ez+foto30-cz+ksN10-en+ksN30-en+sinKS30-ez | 0,5473 | 0,5607 | 0,3122 | 0,3405 | 0,0000 |
| EXP_0642 | voto | foto10-ez+foto30-cz+ksN30-en+sinH10-ez+sinKS30-ez | 0,5474 | 0,5610 | 0,3122 | 0,3405 | 0,0000 |
| EXP_0561 | voto | ksN10-en+ksN30-en+sinKS30-ez | 0,5474 | 0,5607 | 0,3143 | 0,3416 | 0,0000 |
| EXP_0624 | voto | foto10-ez+foto30-cz+ksN30-en+mom30-er+sinKS30-ez | 0,5475 | 0,5612 | 0,3115 | 0,3402 | 0,0000 |
| EXP_0627 | voto | foto10-ez+foto30-cz+ksN10-ez+ksN30-en+sinKS30-ez | 0,5475 | 0,5607 | 0,3114 | 0,3401 | 0,0000 |
| EXP_0255 | voto | fotoMulti-ez+sinKS30-ez | 0,5475 | 0,5622 | 0,3122 | 0,3405 | 0,0000 |
| EXP_0600 | voto | foto10-ez+ksN30-en+sinKS30-ez+sinMom30-ez | 0,5476 | 0,5608 | 0,3107 | 0,3398 | 0,0000 |

## Diez primeros a 15 minutos por esquema

### 2 clases

| ID | Método | Kernels | LL val | LL test | F1 test | Acc. bal. test | R mín. test |
|---|---|---|---|---|---|---|---|
| EXP_0636 | voto | foto10-ez+foto30-cz+ksN10-en+ksN30-en+sinKS30-ez | 0,6897 | 0,6923 | 0,5174 | 0,5174 | 0,5154 |
| EXP_0627 | voto | foto10-ez+foto30-cz+ksN10-ez+ksN30-en+sinKS30-ez | 0,6898 | 0,6924 | 0,5157 | 0,5157 | 0,5115 |
| EXP_0642 | voto | foto10-ez+foto30-cz+ksN30-en+sinH10-ez+sinKS30-ez | 0,6898 | 0,6928 | 0,5131 | 0,5131 | 0,5021 |
| EXP_0579 | voto | foto10-ez+foto30-cz+ksN30-en+sinKS30-ez | 0,6898 | 0,6925 | 0,5173 | 0,5173 | 0,5085 |
| EXP_0576 | voto | foto10-ez+foto30-ez+ksN30-en+sinKS30-ez | 0,6898 | 0,6922 | 0,5164 | 0,5165 | 0,5004 |
| EXP_0618 | voto | foto10-ez+foto30-cz+ksN30-en+ksN30-ez+sinKS30-ez | 0,6898 | 0,6925 | 0,5201 | 0,5202 | 0,5023 |
| EXP_0621 | voto | foto10-ez+foto30-cz+ksN30-en+sinH30-ez+sinKS30-ez | 0,6898 | 0,6926 | 0,5152 | 0,5153 | 0,4972 |
| EXP_0603 | voto | foto10-ez+ksN10-en+ksN30-en+sinKS30-ez | 0,6899 | 0,6921 | 0,5198 | 0,5199 | 0,5148 |
| EXP_0612 | voto | foto10-ez+foto30-cz+foto30-ez+ksN30-en+sinKS30-ez | 0,6899 | 0,6926 | 0,5173 | 0,5174 | 0,4985 |
| EXP_0639 | voto | foto10-ez+foto30-cz+ksN30-en+mom30-mz+sinKS30-ez | 0,6899 | 0,6926 | 0,5168 | 0,5168 | 0,5164 |

### 3 clases

| ID | Método | Kernels | LL val | LL test | F1 test | Acc. bal. test | R mín. test |
|---|---|---|---|---|---|---|---|
| EXP_0630 | voto | foto10-ez+foto30-cz+fotoMulti-ez+ksN30-en+sinKS30-ez | 0,6501 | 0,6631 | 0,3170 | 0,3478 | 0,0103 |
| EXP_0627 | voto | foto10-ez+foto30-cz+ksN10-ez+ksN30-en+sinKS30-ez | 0,6501 | 0,6632 | 0,3154 | 0,3469 | 0,0103 |
| EXP_0636 | voto | foto10-ez+foto30-cz+ksN10-en+ksN30-en+sinKS30-ez | 0,6501 | 0,6634 | 0,3169 | 0,3479 | 0,0085 |
| EXP_0597 | voto | foto10-ez+fotoMulti-ez+ksN30-en+sinKS30-ez | 0,6502 | 0,6628 | 0,3169 | 0,3479 | 0,0085 |
| EXP_0618 | voto | foto10-ez+foto30-cz+ksN30-en+ksN30-ez+sinKS30-ez | 0,6503 | 0,6633 | 0,3151 | 0,3469 | 0,0103 |
| EXP_0642 | voto | foto10-ez+foto30-cz+ksN30-en+sinH10-ez+sinKS30-ez | 0,6503 | 0,6635 | 0,3176 | 0,3481 | 0,0128 |
| EXP_0579 | voto | foto10-ez+foto30-cz+ksN30-en+sinKS30-ez | 0,6503 | 0,6631 | 0,3162 | 0,3474 | 0,0120 |
| EXP_0567 | voto | ksN30-en+sinH10-ez+sinKS30-ez | 0,6503 | 0,6631 | 0,3149 | 0,3469 | 0,0077 |
| EXP_0600 | voto | foto10-ez+ksN30-en+sinKS30-ez+sinMom30-ez | 0,6504 | 0,6626 | 0,3188 | 0,3489 | 0,0120 |
| EXP_0585 | voto | foto10-ez+ksN30-en+ksN30-ez+sinKS30-ez | 0,6504 | 0,6631 | 0,3160 | 0,3475 | 0,0094 |

## Diez primeros a 30 minutos por esquema

### 2 clases

| ID | Método | Kernels | LL val | LL test | F1 test | Acc. bal. test | R mín. test |
|---|---|---|---|---|---|---|---|
| EXP_0627 | voto | foto10-ez+foto30-cz+ksN10-ez+ksN30-en+sinKS30-ez | 0,6907 | 0,6925 | 0,5170 | 0,5199 | 0,4413 |
| EXP_0594 | voto | foto10-ez+ksN10-ez+ksN30-en+sinKS30-ez | 0,6908 | 0,6926 | 0,5171 | 0,5202 | 0,4393 |
| EXP_0432 | voto | ksN10-ez+mom30-mz | 0,6910 | 0,6936 | 0,5065 | 0,5079 | 0,4549 |
| EXP_0315 | voto | ksN10-ez+sinRV30-ez | 0,6910 | 0,6933 | 0,5130 | 0,5159 | 0,4389 |
| EXP_0216 | voto | foto30-ez+ksN10-ez | 0,6910 | 0,6935 | 0,5119 | 0,5154 | 0,4306 |
| EXP_0636 | voto | foto10-ez+foto30-cz+ksN10-en+ksN30-en+sinKS30-ez | 0,6910 | 0,6923 | 0,5180 | 0,5209 | 0,4430 |
| EXP_0177 | voto | ksN10-ez+ksN30-en | 0,6910 | 0,6937 | 0,5046 | 0,5075 | 0,4306 |
| EXP_0582 | voto | foto10-ez+ksN30-en+sinKS30-ez+sinRV30-ez | 0,6910 | 0,6925 | 0,5138 | 0,5174 | 0,4317 |
| EXP_0576 | voto | foto10-ez+foto30-ez+ksN30-en+sinKS30-ez | 0,6911 | 0,6926 | 0,5158 | 0,5195 | 0,4321 |
| EXP_0564 | voto | ksN10-en+ksN30-en+sinRV30-ez | 0,6911 | 0,6926 | 0,5100 | 0,5140 | 0,4238 |

### 3 clases

| ID | Método | Kernels | LL val | LL test | F1 test | Acc. bal. test | R mín. test |
|---|---|---|---|---|---|---|---|
| EXP_0585 | voto | foto10-ez+ksN30-en+ksN30-ez+sinKS30-ez | 0,8117 | 0,8367 | 0,3201 | 0,3582 | 0,0271 |
| EXP_0618 | voto | foto10-ez+foto30-cz+ksN30-en+ksN30-ez+sinKS30-ez | 0,8118 | 0,8370 | 0,3231 | 0,3597 | 0,0288 |
| EXP_0600 | voto | foto10-ez+ksN30-en+sinKS30-ez+sinMom30-ez | 0,8121 | 0,8368 | 0,3194 | 0,3580 | 0,0283 |
| EXP_0576 | voto | foto10-ez+foto30-ez+ksN30-en+sinKS30-ez | 0,8121 | 0,8368 | 0,3228 | 0,3598 | 0,0306 |
| EXP_0510 | voto | foto10-ez+ksN30-en+ksN30-ez | 0,8121 | 0,8377 | 0,3195 | 0,3577 | 0,0283 |
| EXP_0627 | voto | foto10-ez+foto30-cz+ksN10-ez+ksN30-en+sinKS30-ez | 0,8122 | 0,8373 | 0,3239 | 0,3603 | 0,0277 |
| EXP_0597 | voto | foto10-ez+fotoMulti-ez+ksN30-en+sinKS30-ez | 0,8122 | 0,8367 | 0,3218 | 0,3593 | 0,0283 |
| EXP_0630 | voto | foto10-ez+foto30-cz+fotoMulti-ez+ksN30-en+sinKS30-ez | 0,8122 | 0,8371 | 0,3215 | 0,3589 | 0,0300 |
| EXP_0179 | suma | fotoMulti-ez+ksN30-en | 0,8122 | 0,8388 | 0,3312 | 0,3628 | 0,0465 |
| EXP_0525 | voto | foto10-ez+ksN30-en+sinKS30-ez | 0,8123 | 0,8370 | 0,3222 | 0,3593 | 0,0283 |

## Ejecución y límites

Se completaron 635 experimentos KNN y 7 controles. Hubo 0 fallos finales. Durante el registro, Windows bloqueó temporalmente EXP_0198 y EXP_0275. Se verificaron sus archivos y sus doce filas antes de restaurar el estado. El control logit alcanzó el máximo de 250 iteraciones en tres ajustes iniciales y en tres ajustes de cada actualización final. La comparación con logit está sujeta a este límite de convergencia. Se conservan las estimaciones obtenidas y el aviso en el log.

| Etapa | Experimentos |
|---|---|
| 0 | 7 |
| 1 | 143 |
| 2 | 342 |
| 3 | 81 |
| 4 | 36 |
| 5 | 33 |

Las grillas contienen 135.648 puntuaciones de validación. Los promedios usan las probabilidades de sus integrantes sin una nueva búsqueda de k. La tabla maestra conserva 10.476 filas, con los tres cortes de desarrollo de los 30 mejores por etapa y los finalistas. El ranking de cada etapa usa únicamente validación. La robustez de las familias preseleccionadas se interpreta de forma condicional.

La entrada fue una descarga íntegra verificada por MD5 contra [Drive](https://drive.google.com/file/d/1HrM7Q7QMCcF8gYFuhNdkr583a9ABoubd/view). Se procesaron todos los segundos y se hicieron consultas cada media hora. Los resultados no permiten inferir cómo rendiría una consulta por segundo. Los resúmenes de clase se calcularon por adelantado como pide el diseño. El 5 % final no intervino en la selección.

Para más de seis dimensiones se preseleccionaron 320 vecinos por las cuatro componentes principales calculadas en entrenamiento. Se reordenaron en la representación completa. En la suma se usó también una lista de 320. En validación se auditó la fracción de vecinos dentro de la distancia exacta al vecino 200. El archivo veredicto_wf.csv incluye el contraste exacto para cada finalista, sin usarlo para sustituir la elección previa.

Los tripletes y extensiones entran solo tras cerrar la etapa anterior. La condición de avance exige una mejora en los tres horizontes del mismo esquema frente a al menos un subconjunto destacado con el mismo método, más dos victorias en tres cortes por horizonte. Las comparaciones están en continuidad_N.csv.

**Etapa 1.** Se seleccionan las 105 parejas de los primeros 15 kernels y otras 9 entre los restantes con semilla 42. Los 143 individuales producirían 10153 parejas antes de aplicar los tres métodos.

**Etapa 2.** Se evalúan 27 triples distintos. Se extienden las primeras seis parejas distintas con los primeros cinco individuales y se realiza búsqueda codiciosa sobre la primera pareja con los primeros 15. Cada terna se prueba con los tres métodos.

**Etapa 3.** Pasan 23 candidatos. Se extiende EXP_0525 con cada miembro nuevo del top 15 individual.

**Etapa 4.** Pasan 10 candidatos. Se extiende EXP_0579 con cada miembro nuevo del top 15 individual.

**Etapa 5.** Se alcanza el límite de cinco componentes.
