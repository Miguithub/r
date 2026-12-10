# Campañas de diciembre de 2026

| Carpeta | Campaña | Contenido |
|---|---|---|
| `e1_e2/` | E1/E2 neuronal (4–7 dic) | `E1yE2.ipynb`: LSTM, atención y multiescala con 3 clases a 10 y 15 min, orígenes múltiplos del horizonte, purga y semillas fijas (42, 137). Código fuente en `../direccion_btc_v1/e1_e2.py` |
| `e3/` | E3 (8 dic) | Siete variantes con el mismo protocolo (binario, 600 s): `01_LightGBM`, `02_Bayes_Dinamico`, `03_Mezcla_Expertos`, `04_Kronos`, `05_Futures`, `06A_LSTM_Fourier`, `06B_LSTM_Informacional`. Cada notebook tiene hiperparámetros en una celda separada y una tabla de métricas por partición |
| `e4/` | E4 (9 dic) | Pipeline por etapas con runtime fijo: `01`–`02` ingeniería de features en CPU (micro y distribuciones), `03`/`05` pretests en CPU, `04` vecinos en GPU, `06` E4M y `07` E4MC en GPU. Protocolo en [`../docs/E4_diseno.md`](../docs/E4_diseno.md) |

Los datos y los paquetes de código compartido se resuelven por ID desde Drive con la cuenta autenticada. Los resultados de E2 y E3 están en [`../resultados/`](../resultados/).
