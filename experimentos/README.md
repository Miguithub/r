# December 2026 experiments

| Directory | Study | Contents |
|---|---|---|
| [`e1_e2/`](e1_e2/) | Neural E1/E2 (Dec 4–7) | `E1yE2.ipynb` covers LSTM, attention and multiscale models for three classes at 10 and 15 minutes. Forecast origins are spaced by the horizon, with purging and fixed seeds (42 and 137). See the [source code](../direccion_btc_v1/e1_e2.py). |
| [`e3/`](e3/) | E3 (Dec 8) | Seven binary variants at 600 seconds share a protocol. Each notebook has a separate hyperparameter cell and metrics by split. The variants are `01_LightGBM`, `02_Bayes_Dinamico`, `03_Mezcla_Expertos`, `04_Kronos`, `05_Futures`, `06A_LSTM_Fourier` and `06B_LSTM_Informacional`. |
| [`e4/`](e4/) | E4 (Dec 9) | A fixed runtime supports CPU feature engineering for microstructure and distributions (01–02), CPU pretests (03 and 05), GPU neighbor search (04) and GPU models E4M (06) and E4MC (07). See the [protocol](../docs/E4_diseno.md). |
| [`r_coverge/`](r_coverge/README.md) | R Coverge | 635 KNN experiments and seven controls for 10, 15 and 30 minutes. The [release](https://github.com/Miguithub/r/releases/tag/r-coverge-knn-v1) contains the executed notebooks, predictions and confusion matrices. |
| [`e5/`](e5/README.md) | E5 · BTCUSDT direction | Five changes to one baseline at 10, 15 and 30 minutes. The [release](https://github.com/Miguithub/r/releases/tag/e5-direction-v1) includes a CPU notebook, frozen features, predictions, verification code and two English Reels. |

The earlier notebooks use an authenticated Google Drive account to resolve data and shared code packages by ID. The [results directory](../resultados/) contains E2 and E3 outputs. R Coverge uses a [checksum-verified source file](r_coverge/00_dataset_check.json).
