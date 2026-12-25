# E5 evaluation protocol

This document records the rules used for the original experiment. Translating the publication preserves the original targets, selection, thresholds and chronology. The analysis is exploratory. The training history has already been studied in prior experiments.

## Target and population

The single source is the 14-column Binance spot BTCUSDT one-second Parquet file covering April 2023 through October 2026. It contains 113,184,000 rows and 5,490,398,195 bytes. File identity is checked using SHA-256. The sequential market-data read ends after 73,567,800 seconds to cover the last eligible label. No external validation, test or reserved walk-forward observations are scored or used for fitting.

Anchor *i* is the close at (i + 1) half-hours after 2023-04-01 00:00:00 UTC. Every one-second bar must have its expected open time, close timestamp one millisecond before the next second, and availability exactly at that next second. The model only receives bars already available at the decision time. It produces a forecast at every anchor, including those that later prove flat.

For each horizon *h* in 600, 900 and 1,800 seconds, the two classes are **down** (close at *t + h* below close at *t*) and **up** (above). Ties are counted separately per horizon and excluded from model fitting and scoring. Coverage is measured over all directional outcomes. An up forecast requires a probability greater than or equal to the threshold.

Recall for one class is the number of correct predictions for that class divided by its actual count. Report both class recalls and their minimum. Balanced accuracy equals the arithmetic mean of the two recalls. For each class, F1 is twice its true positive count divided by twice its true positives plus its false positives and false negatives. Macro F1 averages the two class F1 scores after pooling the scored confusion counts. No horizon averaging is used.

The project goal is at least 0.88 for macro F1, balanced accuracy and recall separately at every acceptance level and horizon. The acceptance levels have yet to be specified. Volatility regimes route observations to models and do not define acceptance levels. This experiment reports global binary scores for each horizon.

## Selection and chronology

The internal feature screen from experiment 05 used anchor intervals [7200, 27350) for discovery and [27402, 34084) for confirmation. It retained 9, 22 and 12 individual features and 32, 54 and 3 groups passing the interaction information (II) screen at 10, 15 and 30 minutes respectively. Each group contributes a joint categorical variable based on the training terciles of its constituent features. The model also uses all distinct constituent columns. The counts of unique continuous components within each horizon are 47, 66 and 20. The 92-column package deduplicates components across horizons.

The group list stays fixed after confirmation. Rank transforms, tercile cuts, scalers, regime boundaries and model parameters are fitted only on eligible training observations at each forecast origin. The volatility control is a prior out-of-sample forecast. E4 reference intervals and bands end before use. The convergence plan reaches its final cutoff before the first E5 block.

The model refits on expanding history from anchor 7200 at the start of each block. A training example may be included only if its anchor is at most the first forecast anchor minus 51. This leaves at least 24 hours after its label matures.

| Block | First UTC decision | Last UTC decision | Use |
|---|---|---|---|
| 1 | 2025-03-12 04:30 | 2025-04-16 06:00 | Initialize the ensemble and threshold |
| 2 | 2025-04-16 06:30 | 2025-05-21 08:00 | Score all steps |
| 3 | 2025-05-21 08:30 | 2025-06-25 09:30 | Score all steps |
| 4 | 2025-06-25 10:00 | 2025-07-30 11:00 | Score all steps |

## Model sequence

0. **Baseline.** A 48-tree LightGBM classifier uses the prior feature selection, joint categories, log volatility forecast, UTC half-hour slot and previous direction over the matching horizon.
1. **Specialists.** Use training terciles of six-hour realized volatility to route forecasts. Average the global and corresponding specialist probabilities with equal weights.
2. **Order flow.** Compare net aggressive volume as a share of total volume with the price response scaled by realized volatility. Use 1-, 5-, 10-, 15-, 30- and 60-minute windows. Refit the global model and specialists.
3. **Multiple scales.** Add agreement across simultaneous price and flow windows, 32 historical KS measures and differences across KS scales. Refit the models again.
4. **Ensemble.** Compare probabilities from the first four rows, a ridge logistic model and a shallower tree model focused on flow. Rank candidates by earlier out-of-sample log loss. Skip candidates whose binary errors correlate by at least 0.85 with any retained candidate. Penalize positive shared errors in the weights. The weights sum to one.
5. **Adaptive threshold.** Apply a decision threshold from 0.440 to 0.560 in steps of 0.005. Maximize recent macro F1 minus 8 times the squared distance from 0.5. Break ties by proximity to 0.5 and then the smaller threshold. All earlier stages use 0.5. The last two stages share probabilities and log loss.

At the start of every scoring block and each subsequent 336-anchor interval within it, take at most 2,688 eligible prior anchors. The most recent 672 anchors supply threshold calibration. The weight window ends at least 51 anchors before calibration begins. The calibration window ends 51 anchors before the next update. These intervals are defined in clock time before removing ties. The procedure yields 18 updates per horizon.

## Uncertainty and verification

Use 5,000 paired bootstrap draws over consecutive blocks of up to 48 half-hour anchors. Each draw uses the same block counts for every stage within a horizon. The 2.5th and 97.5th percentiles summarize uncertainty for macro F1 and paired changes. The intervals are descriptive and do not correct for searching across methods or previously explored data.

The one-sided Diebold–Mariano statistic tests a reduction in log loss relative to the baseline. It uses a Bartlett heteroskedasticity and autocorrelation consistent variance estimate with 48 lags. Benjamini–Hochberg adjustment covers 12 distinct probability comparisons, four per horizon. The threshold stage inherits the ensemble's log-loss test.

The engine checks input hashes, timestamps, historical reference windows, minimum embargoes, class metrics and the invariance of earlier features and decisions when later values are perturbed. The independent verifier recomputes decisions, class counts and scores from the archived predictions. A future confirmation study needs untouched observations.
