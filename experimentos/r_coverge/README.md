# R Coverge · BTCUSDT nearest-neighbor experiments

Can the behavior of Bitcoin after similar market conditions help predict its direction **10, 15 or 30 minutes ahead**? This study compares 635 KNN configurations and seven controls on the same one-second BTCUSDT history. It screens representations for a future neural model.

**The strongest result concerns probability estimates.** Averaging predictions from several kernels reduced walk-forward log loss relative to the selected single kernel in all six tasks. Macro F1 improved only for binary direction at 10 and 30 minutes. The evidence for an advantage over the selected controls remains inconclusive.

[Final metrics](veredicto_wf.csv) · [Selected kernels](finalistas.csv) · [Excel workbook](TABLA_MAESTRA.xlsx) · [Full report in Spanish](INFORME_FINAL.md) · [Download all experiments](https://github.com/Miguithub/r/releases/tag/r-coverge-knn-v1)

## What was measured

The target is the log change in the close from the forecast origin to exactly 600, 900 or 1,800 seconds later.

- **Binary** uses down and up. Exact zero returns are excluded from voting and scoring.
- **Three classes** use down below −0.002, neutral from −0.002 through +0.002 inclusive, and up above +0.002. The decision is the most probable class.
- **Recall** for a class is the fraction of its true cases identified correctly. The reported minimum recall is the lowest class recall. Balanced accuracy is the mean class recall. Macro F1 is the unweighted mean of the class F1 scores.

The project requires all three metrics to reach 0.88 separately at every horizon and acceptance level. The levels remain unspecified. **None of the six exploratory tasks meets the joint target.**

## Walk-forward results

Validation log loss, with Brier score as the tiebreaker, selected a single kernel, an ensemble and a control for each task. The table shows the selected ensembles on the last 5% of the timeline, from August 27 through October 31, 2026 UTC. There were 3,143 forecast origins before binary exclusions.

| Minutes | Classes | Ensemble | Scored | Macro F1 | Balanced accuracy | Min recall | Down recall | Neutral recall | Up recall |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 2 | EXP_0516 | 3,134 | 0.5130 | 0.5141 | 0.4678 | 0.5604 | — | 0.4678 |
| 15 | 2 | EXP_0636 | 3,139 | 0.4982 | 0.4983 | 0.4918 | 0.5048 | — | 0.4918 |
| 30 | 2 | EXP_0627 | 3,142 | 0.5106 | 0.5138 | 0.4203 | 0.4203 | — | 0.6073 |
| 10 | 3 | EXP_0567 | 3,143 | 0.3129 | 0.3360 | 0.0000 | 0.0000 | 0.9989 | 0.0091 |
| 15 | 3 | EXP_0630 | 3,143 | 0.3128 | 0.3397 | 0.0034 | 0.0034 | 0.9984 | 0.0174 |
| 30 | 3 | EXP_0585 | 3,143 | 0.3224 | 0.3543 | 0.0088 | 0.0088 | 0.9920 | 0.0621 |

The 10-minute three-class model identified **0 of 239 declines and 2 of 220 rises**. Its high neutral recall hides the directional errors. The [confusion counts](figures/confusiones.csv) and charts for [10](figures/matriz_confusion_h10.png), [15](figures/matriz_confusion_h15.png) and [30 minutes](figures/matriz_confusion_h30.png) show the actual class counts.

All six [95% intervals for the log-loss gain over the control](incertidumbre_wf.csv) include zero. These descriptive intervals use 2,000 paired bootstrap samples of UTC days with seed 42. They do not adjust for the search over configurations. Several logistic regression fits reached the 250-iteration limit. Repeating finalist retrieval with exhaustive search changed some individual decisions. The highest binary KNN macro F1 in that check was 0.5136.

## How similarity was defined

A kernel specifies the input variables, lookback, transformation and distance. The forecast horizon and the number of neighbors are separate choices. The [kernel catalog](01_kernels.csv) describes all 143 individual variants.

| Representation | History and features |
|---|---|
| Return distribution | 60, 600 or 1,800 one-second returns. Positive and negative Kolmogorov–Smirnov differences within lower, middle and upper **value** terciles, using a normal reference, the previous 24 hours or the previous seven days. Empirical references exclude the current block. |
| Market state | Returns, variance, skewness, excess kurtosis, realized volatility, range, candle body, trading activity, taker imbalance and VWAP relative to the close, over 1, 10 and 30 minutes. |
| Ordered sequences | 10 or 30 one-minute observations of return, volume, net flow or realized volatility. The implementation of `rvvseq` takes the square root of summed squared returns for each minute. |
| Longer context | Six half-hour returns, six hours of minute-level volatility summarized by Fourier bands, 24-hour activity and volatility, and UTC time of day. |

The search used Euclidean, cosine and regularized Mahalanobis distances, with standard, robust or no scaling depending on the kernel. For representations wider than six dimensions, a four-component projection fitted on training data shortlisted 320 observations for reranking. The [retrieval audit](auditoria_vecinos_1.csv) and [second audit](auditoria_vecinos_2.csv) record sensitivity to this approximation.

The five stages contained **143 singles, 342 pairs, 81 triples, 36 four-kernel models and 33 five-kernel models**. Combinations used feature concatenation, summed distances or mean class probabilities. Neighborhood sizes were 1, 3, 5, 10, 20, 50, 100 and 200. Weighting options included uniform, inverse distance, Gaussian and Epanechnikov. Probability averages reused the selected settings of each member.

All six selected ensembles averaged probabilities and included `ksN30-en`, the unscaled Euclidean comparison of six normal-reference KS statistics over 30 minutes. Later stages extended earlier candidates, so these appearances are dependent. A useful next test is to remove that component on a fresh time period and compare movement detection with direction conditional on a move.

## Data and timing

[Source Parquet on Google Drive](https://drive.google.com/file/d/1HrM7Q7QMCcF8gYFuhNdkr583a9ABoubd/view) · [Data audit](00_dataset_check.json) · [Chronological splits and class counts](00_clases.csv)

The pipeline reads all 14 columns and 113,184,000 seconds from April 1, 2023 through October 31, 2026 UTC. It checks the expected MD5 `02236db2a4c9763db2c59a1278e1040b`, continuity, availability timestamps, missing values and positive closes. The source file remains on Drive.

One forecast is issued every 30 minutes for all three horizons. The 62,880 half-hour blocks are divided chronologically into 65% training, 15% validation, 15% test and 5% final evaluation. The first week supplies history. Two origins are removed before each split boundary and the last origin lacks a future price. This leaves 40,534 training, 9,430 validation, 9,430 test and 3,143 final origins.

Scaling and retrieval use earlier training observations. Validation determines settings and candidate expansion. Three rolling development folds check the top 30 entries per stage. The final evaluation updates the historical bank and transformations before each of three consecutive blocks with hyperparameters held fixed.

## Files and audit trail

| File | Contents |
|---|---|
| [Experiment registry](02_registro.csv) | ID, stage, kernels, method, worker, completion status and relative path for each executed notebook |
| [Master CSV](TABLA_MAESTRA.csv) | 10,476 rows at calculation precision. Filter `split` by `val`, `test`, `desarrollo`, `wf` or `wf_bloque`. Keep the pooled `wf` result separate from its three component blocks. |
| [Compressed search table](GRILLA_VALIDACION.csv.gz) | 135,648 validation scores, including the settings that were discarded |
| [Audit summary](auditoria_final.json) | Notebook checks, duplicate counts and recomputation of 18 finalist results from 56,574 prediction rows |
| [Archive manifest](MANIFIESTO.csv) | Experiment ranges, file counts, sizes and hashes for all 17 result archives |
| [Protocol](00_brief.md) and [report](INFORME_FINAL.md) | Original Spanish study notes, search rules, comparisons and limitations |

## Reproduction

### Inspect or verify the published run

The tables above can be read without downloading the source data. The [release](https://github.com/Miguithub/r/releases/tag/r-coverge-knn-v1) also contains the executed notebooks, logs, settings, predictions and confusion matrices.

1. Download `00_codigo_e_informes.zip` and the result ZIPs to a new directory. Use `SHA256SUMS.txt` to verify the downloads. Extract the code archive and each result archive into the same directory. A single experiment only needs the code and the volume listed for its ID. Full verification needs all 17 result archives.
2. Use Python 3.12 with `python -m pip install -r requirements.txt`. Set `BTC_PARQUET` to the local copy of the linked file. The default is `~/Downloads/BTCUSDT-1s-merged-2023-04-to-2026-10.parquet`. If absent, the loader tries the same Drive ID through `gdown` and stops on a checksum mismatch.
3. Run `python verificar.py` from the extracted directory. It checks saved notebook outputs, registry entries, individual results, validation grids and walk-forward metrics. To repeat one experiment, open its `notebook.ipynb` in that environment. The first run can take time to build the feature cache.

### Run a fresh search

Copy the Python files, `requirements.txt` and `00_brief.md` to a separate empty directory. Use the same source file and dependencies. Set `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` to 1. Run the following commands in order.

```sh
python datos.py
python vectores.py
python campana.py init
python campana.py 1 1
python campana.py 1 2
python etapas.py 1
```

Repeat the last three commands for each subsequent stage registered in `02_registro.csv`, replacing the stage number and keeping worker IDs 1 and 2. This run reached stage 5. After the last stage closes, run the following commands.

```sh
python final_wf.py
python grillas.py
python exactitud.py 1
python exactitud.py 2
python informe.py
python verificar.py
python laminas.py
```

The CSV is the authoritative numerical output. The published Excel workbook is a formatted view of the original run. If a batch is interrupted, stop its workers before running `python recuperar.py` to reconcile complete experiments and requeue incomplete ones.
