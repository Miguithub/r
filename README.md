# BTC direction (alta frecuencia): datos auditados, volatilidad y clasificadores

> EN: Research line on BTCUSDT direction forecasting from 113M audited one-second prices: data contracts, EDA, mutual information, LSTM/attention/memory models and a 7-family comparison (LightGBM, Bayesian, mixture of experts, Kronos, futures) under strict temporal splits.

Línea de investigación sobre la dirección del precio de Bitcoin a 10, 15 y 30 minutos. Empieza con una base de datos de 1 s auditada y contratos de causalidad, sigue con el diagnóstico de volatilidad e información mutua, y termina en campañas de modelos comparadas contra baselines fuertes con particiones temporales separadas.

**Pregunta:** ¿hay señal para anticipar si BTC sube o baja en 10, 15 y 30 minutos, evaluando sin fuga de información y contra baselines fuertes?

## Resultados clave

| Etapa | Tarea | Resultado | Comparador |
|---|---|---|---|
| Datos (dic-2026) | Auditoría de BTCUSDT a 1 s | 113.184.000 filas; 0 saltos ≠ 1 s; 0 OHLC inválidos; 0 discrepancias compra + venta = total | Hash SHA-256 fijado |
| Movimiento vs signo (oct-2026) | Clasificación a 5 min | BA 0,623 para **salir del neutral**, contra 0,524 para el **signo** | Mismo diseño |
| E2 neuronal (dic-2026) | 3 clases, 10 min, test | Mediana LSTM: F1 0,349 / BA 0,353 (120 configuraciones) | Persistencia: 0,394 |
| E3 (dic-2026) | Signo binario a 600 s, test nov-2026 (4.316 casos, 30 días) | Siete familias con BA 0,518–0,531; la mejor es la mezcla de expertos (F1 0,5305 / BA 0,5306) | Selección y umbral elegidos solo con calibración |

```mermaid
xychart-beta
    title "E3 · Balanced accuracy en test (binario, 600 s)"
    x-axis ["Expertos", "Kronos", "Futuros", "LightGBM", "Bayes", "LSTM Fourier", "LSTM info"]
    y-axis "BA" 0.5 --> 0.54
    bar [0.5306, 0.5255, 0.5254, 0.5224, 0.5216, 0.5189, 0.5182]
```

**Lectura:**
- Predecir que habrá un movimiento es bastante más fácil que predecir hacia dónde va.
- La LSTM mediana no supera a la persistencia en 3 clases a 10 minutos.
- En binario a 600 s, siete familias muy distintas convergen a una señal débil pero consistente, en torno a BA 0,52–0,53.

**Resultado:** hay una señal débil pero estable (BA 0,52–0,53, donde el azar es 0,50) y replicada en siete familias de modelos. Próximo paso: confirmarla en un bloque temporal posterior intacto ([diseño E4](docs/E4_diseno.md)).

**Stack:** Python · PyTorch · LightGBM · XGBoost · DuckDB · PyArrow · statsmodels · arch · scikit-learn · Kronos-mini (Hugging Face)

## Datos

| Campo | Valor |
|---|---|
| Fuente | Binance spot BTCUSDT, 1 s, UTC, abr-2023 → oct-2026 |
| Tamaño | 113.184.000 filas · 5,49 GB · SHA-256 `b7a6a9c9…5823be7` |
| Contrato | `available_at_utc` para toda señal y unión; barras de 10 y 15 s cerradas (43 meses × 2 frecuencias = 86 Parquet con manifiesto) |
| Flujo | 8.759.015 filas con volumen quote cero, tratadas con máscara de disponibilidad (sin dividir por cero) |
| E3 | Test de noviembre de 2026 a partir de una descarga posterior al dataset rector |

## Punto de partida: volatilidad base

El [análisis preexperimental](docs/volatilidad_base/README.md) (1-dic-2026) muestra lo siguiente:
- 45 % de ceros y curtosis de 727 a 1 s, que bajan a 18 % y 99 a 10 s;
- persistencia GARCH mensual ≈ 1;
- 27 regímenes de varianza.

De ahí salen tres decisiones: trabajar con barras de 10 s, usar persistencia, EWMA y HAR como baselines, y hacer bootstrap por días.

## Proceso: cómo evolucionó la pregunta

| Fecha (edición) | Etapa | Qué se aprendió |
|---|---|---|
| 14–16 oct 2026 | **BS, movimiento y dirección** (`r_v2`→`r_v4`): ordinal de 5 clases, reglas de decisión, binario y movimiento | La magnitud se predice mejor que el signo, lo que motiva separar P(movimiento) y P(subida \| movimiento) (formulación *hurdle*) |
| 16–24 nov 2026 | **Cuatro líneas calibradas** (memoria cruzada, hurdle clásico, hurdle histórico y *quantile gate*; 540 filas por semillas) y **convergencias** (3.276 filas de baselines: mayoría, frecuencia móvil y persistencia, de 5 a 3.600 s) | Primera batería sistemática de baselines por horizonte |
| 22 nov 2026 | **Información mutua** (`variables_MI_v3_1`): 2.400 filas de screening, 3 folds | Las features que más aparecen en el top 5 son distancia, r, `ewma_6`, `r_min`, retorno k1 y rango. Son candidatas a ablación, no selección final |
| 27 nov 2026 | **E1 multihorizonte** (`r_v1`) y EDA modular por variable | Pipeline de 1 s con DuckDB y escritura incremental |
| 1 dic 2026 | Auditoría del dataset y **volatilidad base** | Contrato de datos y frecuencia de trabajo |
| 4–7 dic 2026 | **E1/E2 neuronal**: 1.490 filas, 1.304 de ellas LSTM; 3 clases a 10 y 15 min; purga y orígenes múltiplos del horizonte | Test a 10 min: la mediana de las redes queda por debajo de persistencia, lo que indica que atención, multiescala y FiLM deben justificarse con ablaciones |
| 8 dic 2026 | **E3**: 14 configuraciones de 7 variantes, binario a 600 s | Señal débil y estable entre familias (tabla de abajo) |
| 9 dic 2026 | **E4M / E4MC**: contrato final, ingeniería de features por checkpoints y arquitectura multifamilia | Protocolo de confirmación en datos no consultados |

### E3: siete familias, una misma partición temporal

Train ene-2025 → jun-2026 · selección jul–ago · calibración del umbral sep–oct · test nov-2026. Orígenes cada 10 minutos, purga en las fronteras, imputación, winsorización y escalado ajustados solo en train.

| Variante | Qué es | F1 | BA |
|---|---|---:|---:|
| Mezcla de expertos | Continuación y reversión condicionadas al momentum, con compuerta aprendida | 0,5305 | 0,5306 |
| Kronos | Encoder Kronos-mini congelado + logística regularizada | 0,5245 | 0,5255 |
| Futuros | LightGBM + OHLCV y flujo del perpetuo, basis y distancias entre distribuciones | 0,5253 | 0,5254 |
| LightGBM | Precio, flujo, riesgo y volumen | 0,5213 | 0,5224 |
| Bayes dinámico | Logística con estado *random walk* (Laplace/EKF), prequential | 0,5201 | 0,5216 |
| LSTM Fourier | Atención con sesgo espectral y memoria de 3/30 días | 0,5153 | 0,5189 |
| LSTM informacional | Atención con sesgos JS, overlap y distancia a contextos lejanos | 0,5134 | 0,5182 |

El intervalo de macro F1 se obtiene por bootstrap de días (499 réplicas). Ver [`resultados/e3_comparacion.csv`](resultados/e3_comparacion.csv).

### E4: confirmación
El protocolo de confirmación (horizontes de 600/900/1800 s, binario y 3 clases, particiones con embargo y holdout bloqueado por código, arquitecturas E4M y E4MC) está en [`docs/E4_diseno.md`](docs/E4_diseno.md).

## Estructura

| Carpeta o archivo | Función |
|---|---|
| `data_pipeline/` | Construcción del Parquet de 1 s 2023–2026 y merges mensuales |
| `eda/` | EDA modular: preparación general, seis análisis por variable y consolidación |
| `notebooks/r_v1.ipynb` | E1 multihorizonte |
| `notebooks/r_converge.ipynb` | Experimento distribucional y convergencias |
| `notebooks/mem_cruzada_v3_2.ipynb` | Cuatro líneas calibradas y memoria cruzada |
| `notebooks/variables_MI_v3_1.ipynb` | Información mutua, dependencia rezagada y condicional |
| `notebooks/direccion_complemento.ipynb` | Comparadores recurrentes, econométricos e históricos |
| `experimentos/e1_e2/` · `experimentos/e3/` · `experimentos/e4/` | Notebooks de las campañas E1/E2, E3 (siete variantes) y E4 (ingeniería, pretests, E4M y E4MC) |
| `direccion_btc_v1/` | Dirección a 5, 10 y 15 s y código fuente de E1/E2 (`e1_e2.py`) |
| `results/` | Resúmenes GARCH archivados (original y Close) |
| `resultados/` | Tablas de E2 y E3 |
| `docs/volatilidad_base/` | Resumen del análisis preexperimental |
| `docs/E4_diseno.md` | Protocolo de confirmación E4 |

## Reproducir

1. `pip install -r requirements.txt` (para PyTorch, usar una GPU en Colab).
2. Preparar `BTCUSDT-1s-merged-2023-04-to-2026-10.parquet` con `data_pipeline/BTC_1s_2023_2026.ipynb` y verificar el SHA-256.
3. Para el EDA, ejecutar `eda/01_Preparacion_general.ipynb`, luego los seis `02_*.ipynb` y por último `03_General_resultados.ipynb`.
4. Para los experimentos, abrir el notebook elegido, revisar el panel de configuración (fuente, horizonte, target, switches) y ejecutar en orden.

## Ramas

| Rama | Contenido |
|---|---|
| `main` | Datos, EDA, campañas E1–E4 y resultados |
| `bs-oct2026` | Experimentos de octubre de 2026 (`r_v2`–`r_v4`): movimiento frente a dirección |

## Límites

- El test de noviembre de 2026 ya fue consultado en E3, así que se reserva un bloque posterior intacto para la confirmación final.
- Elegir entre 14 configuraciones introduce sesgo de selección. Los intervalos por días no lo corrigen.
- Las cifras de cada etapa usan poblaciones, etiquetas y relojes distintos, y no forman una curva de progreso.
- Kronos se usa como encoder congelado, sin fine-tuning. La variante de futuros no incluye funding, interés abierto ni liquidaciones.
