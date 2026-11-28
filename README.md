# BTC: dirección de retornos, memoria histórica y análisis de datos

Investigación en series financieras de alta frecuencia: construcción de datos de BTCUSDT, diagnóstico estadístico y clasificación de retornos mediante LSTM, atención sobre episodios históricos y XGBoost. El repositorio reúne las versiones de trabajo recuperadas de Drive en noviembre de 2026.

**Entrada recomendada:** [r_v1](notebooks/r_v1.ipynb), el experimento reciente E1 multihorizonte. Para entender los datos antes de entrenar, comenzar por [el EDA modular](eda/00_LEEME.md).

## Qué demuestra el código

- Procesamiento de Parquet con DuckDB y PyArrow, cachés y escritura incremental para limitar RAM.
- Features temporales, wavelets causales, descriptores Fourier y volatilidad auxiliar fuera de muestra.
- Recuperación de episodios históricos y atención cruzada; comparación de contextos y capacidad recurrente.
- Separación temporal de entrenamiento, calibración, selección post-hoc y evaluación.
- Exportación de probabilidades, matrices de confusión, métricas por clase y registros de ejecución.

## Mapa del proyecto

| Archivo o carpeta | Función |
|---|---|
| [data_pipeline/BTC_1s_2023_2026.ipynb](data_pipeline/BTC_1s_2023_2026.ipynb) | Preparación de la fuente mensual de BTC a 1 s, con merge local y publicación final en Drive |
| [data_pipeline/merge.ipynb](data_pipeline/merge.ipynb) | Variante del merge; revisar su configuración antes de elegirla |
| [eda/](eda/) | Preparación compartida, seis análisis por variable y consolidación de resultados |
| [notebooks/r_v1.ipynb](notebooks/r_v1.ipynb) | E1 multihorizonte y variantes de capacidad, memoria y definición del target |
| [notebooks/r_converge.ipynb](notebooks/r_converge.ipynb) | Experimento distribucional, rama lenta y análisis post-hoc |
| [notebooks/mem_cruzada_v3_2.ipynb](notebooks/mem_cruzada_v3_2.ipynb) | Comparaciones E1–E4 y ablaciones de calibración |
| [notebooks/variables_MI_v3_1.ipynb](notebooks/variables_MI_v3_1.ipynb) | Información mutua, dependencia rezagada y condicional |
| [notebooks/direccion_complemento.ipynb](notebooks/direccion_complemento.ipynb) | Comparadores de dirección: modelos recurrentes, econométricos e históricos |
| [direccion_btc_v1/](direccion_btc_v1/) | Versión anterior y su documentación detallada |

Los notebooks son experimentos alternativos: no es necesario ejecutar todos en secuencia. Los nombres de clase y las bandas cambian entre versiones; comparar predicciones exige alinear target, horizonte y orígenes.

## Ejecución

1. Abrir el notebook elegido en Google Colab y guardar una copia propia.
2. Ejecutar su celda de dependencias y revisar el panel maestro, las rutas de entrada y salida y los switches antes de lanzar una corrida.
3. Para `r_v1`, preparar `BTCUSDT-1s-merged-2023-04-to-2026-10.parquet` y ajustar `SOURCE`. Los experimentos anteriores pueden esperar `BTC_1s_2023_2025.parquet`; no son contratos intercambiables.
4. Para el EDA, copiar toda la carpeta `eda/` a Drive y configurar `BTC_NOTEBOOK_DIR` con su ruta montada. Configurar `BTC_DATASET_ID` con el ID de la fuente autorizada propia; el valor predeterminado requiere acceso al dataset original. Ejecutar `01_Preparacion_general.ipynb`, después los seis `02_*.ipynb` uno por uno y finalmente `03_General_resultados.ipynb`. Mantener el motor y su respaldo junto a ellos. El paso 03 reúne resultados guardados sin repetir los cálculos estadísticos.
5. Usar CPU para el EDA; evaluar una GPU para las LSTM de PyTorch. El código que descarga o autentica Drive está orientado a Colab. Los datos completos y el entrenamiento pueden requerir muchas horas.

La [lista de dependencias](requirements.txt) es orientativa para inspección local. Las celdas de instalación de cada notebook describen su entorno específico; no se validó una única combinación de versiones para todos los experimentos.

## Validación e interpretación

El EDA incluye retornos, distribuciones, dependencia, Fourier, GARCH y matrices MI/CMI. Las etiquetas futuras se usan como objetivos: su disponibilidad no convierte esos valores en features utilizables al emitir una predicción.

Los controles temporales y de checkpoints forman parte de la implementación; no equivalen a una certificación universal de ausencia de leakage. Cada corrida debe comprobar la maduración de etiquetas, la purga, el ajuste de escaladores y los mismos orígenes en las comparaciones.

Esta publicación verifica estructura y sintaxis; no repite el entrenamiento completo ni ofrece un ranking nuevo de modelos. Las copias importadas se publican sin salidas para evitar mezclar resultados de configuraciones anteriores. El éxito predictivo requiere medición fuera de muestra; rentabilidad requeriría además costos, latencia y deslizamiento.

## Trazabilidad

[Manifiesto de fuentes](docs/source_manifest.json): nombre de origen, fecha de modificación, identificador de Drive y hashes antes/después de limpiar salidas. Los enlaces de origen requieren permisos; el código está versionado aquí y los datasets no se incluyen.

## Verificación de esta publicación

[Informe estático por archivo](docs/validation.json). Valida estructura y sintaxis; no sustituye la ejecución con datos ni la evaluación de los modelos.
