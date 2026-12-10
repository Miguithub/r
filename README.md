# BS · movimiento y dirección de BTC a 5 minutos (octubre 2026)

Rama histórica de la línea [btc-direction-hf](https://github.com/Miguithub/btc-direction-hf). Contiene los experimentos de octubre de 2026 que separaron por primera vez **movimiento** (salir de la banda neutral) y **dirección** (signo del retorno).

| Notebook | Pregunta experimental |
|---|---|
| [r_v2](notebooks/r_v2.ipynb) | Clasificación ordinal de 5 clases con pérdidas alternativas, referencias logísticas y Dirichlet |
| [r_v3](notebooks/r_v3.ipynb) | Probabilidades, reglas de decisión y stacking causal |
| [r_v4](notebooks/r_v4.ipynb) | Dirección binaria, movimiento significativo y comparación con tres clases |

**Hallazgo (comparación rv4, 16-oct-2026):** el máximo de balanced accuracy fue 0,623 para movimiento contra 0,524 para el signo. Predecir la magnitud no alcanza para predecir la dirección. Esto motivó la formulación *hurdle*, P(movimiento) × P(subida | movimiento), de las campañas siguientes.

**Ejecución:** abrir el notebook en Colab, proveer `BS.parquet` y ajustar `CARPETA_BS`. Revisar el target, las bandas, las semillas y los switches del panel de configuración. Las métricas se reportan por clase, con matrices de confusión y bootstrap por bloques.
