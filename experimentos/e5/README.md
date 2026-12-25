# E5 · Can five model changes improve Bitcoin direction forecasts?

The highest macro F1 came from a different stage at each horizon. **Price and order flow scored highest at 10 minutes, the ensemble at 15 minutes, and the baseline at 30 minutes.** The complete system gained 0.75 and 0.31 percentage points at the two shorter horizons and lost 0.29 points at 30 minutes. All three paired 95% intervals include zero.

[Open the notebook in Colab](https://colab.research.google.com/github/Miguithub/r/blob/main/experimentos/e5/E5_walk_forward.ipynb) · [View the notebook](E5_walk_forward.ipynb) · [Download the study](https://github.com/Miguithub/r/releases/download/e5-direction-v1/E5_direction_v1.zip) · [Evaluation protocol](PROTOCOL.md)

## What changed at each step?

The baseline uses selected features, interactions that passed a synergy screen and three controls. Steps 1–3 successively extend this model. Step 4 combines candidate forecasts, including earlier stages. Step 5 changes the classification threshold while keeping the ensemble probabilities fixed.

| Stage | 10 min | 15 min | 30 min |
|---|---:|---:|---:|
| 0 · Baseline | 53.26% | 52.94% | **52.58%** |
| 1 · Volatility specialists | 54.00% | 52.55% | 52.28% |
| 2 · Price and order flow divergence | **54.54%** | 53.44% | 52.42% |
| 3 · Agreement across time scales | 53.72% | 52.58% | 52.30% |
| 4 · Error-aware ensemble | 54.42% | **53.70%** | 51.98% |
| 5 · Adaptive threshold | 54.01% | 53.25% | 52.29% |

Each cell is macro F1 on the same three internal walk-forward blocks for its horizon. Bold values identify the highest historical scores. Using those values to select a model would require a fresh evaluation period.

## How reliable were the changes?

| Horizon | Scored cases | Ties | Balanced accuracy | Down recall | Up recall | Change in macro F1 vs. baseline, percentage points (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| 10 min | 5,047 | 3 | 54.07% | 50.42% | 57.73% | +0.75 (−0.38 to +1.87) |
| 15 min | 5,046 | 4 | 53.26% | 52.71% | 53.81% | +0.31 (−0.66 to +1.28) |
| 30 min | 5,049 | 1 | 52.35% | 54.40% | 50.29% | −0.29 (−1.36 to +0.71) |

The full model beat the baseline in three of three blocks at 10 minutes, two at 15 minutes and none at 30 minutes. The threshold adjustment helped balance the class recalls at 10 minutes but lowered macro F1 relative to the ensemble there. Differences use the unrounded values in [metrics.csv](results/metrics.csv).

The 15-minute ensemble improved log loss by 0.001775 against the baseline (one-sided Diebold–Mariano test, adjusted q = 0.047 across 12 comparisons). This test concerns probability estimates. The uncertainty around the change in classification F1 remains substantial.

### Scope

Forecasts are issued every 30 minutes. The target is the direction of the BTCUSDT spot close 600, 900 or 1,800 seconds later. The three scored blocks span **April 16 through July 30, 2025 UTC**. A preceding block supplies historical out-of-sample predictions for the first ensemble fit and threshold calibration. This explains the difference between the three-block baseline here and the four-block score in experiment 05.

The run checked the full 113,184,000-row file by SHA-256 and processed the 73,567,800 consecutive seconds needed for training history and labels. This is an internal evaluation on previously explored history. External validation, test and walk-forward periods stayed closed. The project requires macro F1, balanced accuracy and recall of at least 0.88 at every acceptance level and horizon. Acceptance levels are unspecified and the target remains unmet. The study measures classification performance and makes no estimate of trading returns.

## Video summaries

Both silent Reels are 18.7 seconds long and use on-screen English captions. Each is a vertical 720 × 1280 H.264 video at 30 fps.

- [Which model scored highest?](https://github.com/Miguithub/r/releases/download/e5-direction-v1/01_btc_forecast_horizons.mp4) follows the six rows at each horizon.
- [Did all five changes help?](https://github.com/Miguithub/r/releases/download/e5-direction-v1/02_btc_model_uncertainty.mp4) shows the paired confidence intervals and the time split.
- [Captions and transcripts](REELS.md) include both scripts and their underlying numbers.

## Reproduction

**Audit the stored predictions without market data.** Download and extract the [English study archive](https://github.com/Miguithub/r/releases/download/e5-direction-v1/E5_direction_v1.zip). From its directory, run the commands below with Python 3.12. The verifier checks file hashes, chronological boundaries, ensemble weights, thresholds, confusion counts and scores for each horizon and block.

```sh
python -m pip install -r requirements.txt
python verify.py
```

**Repeat the model fits.** Supply the original `BTCUSDT-1s-merged-2023-04-to-2026-10.parquet` in your Downloads folder or set `BTC_PARQUET` to its full path. The required SHA-256 is `b7a6a9c94c1a2a87a98a1db58e10e3b1c929e8f7057b6e21d7e9b9f7f5823be7`. The [source pipeline](https://github.com/Miguithub/r/tree/main/data_pipeline) documents the upstream data. The market file is external to this release.

The archive includes `E5_inputs.npz`. When working from a clone, download [that package](https://github.com/Miguithub/r/releases/download/e5-direction-v1/E5_inputs.npz) beside `engine.py` or set `E5_PACK`. The notebook can download it automatically. The package freezes the prior feature screening and historical volatility and convergence estimates. This reproduction starts from those estimates. It rebuilds the labels, pressure and return windows, all model fits, calibrations and metrics from the original Parquet and the fixed inputs.

```sh
python engine.py
```

New runs write to `output/results/<run-id>`. Pass that directory to `python verify.py` to audit a new run. Saved blocks under `output/checkpoint/<run-id>` let the same command resume interrupted work. Set `E5_OUT` to choose another output folder. The reference run used local CPU execution. The notebook also supports a mounted Colab Drive.

## Results and audit trail

| File | What to inspect |
|---|---|
| [Metrics](results/metrics.csv) | 18 comparisons, uncertainty intervals, class scores and probability tests |
| [Blocks](results/blocks.csv) | 54 evaluations across the three scoring periods |
| [Splits](results/splits.csv) | 12 expanding fits, embargoes and volatility cutoffs |
| [Adaptation](results/adaptation.csv) | 54 updates to the mixture weights and decision threshold |
| [Feature provenance](results/provenance.json) | Feature definitions, origin times, historical reference plan and input digests |
| [Run manifest](results/run.json) | Versions, code hash, time boundaries and file checksums |
| [Release archive](https://github.com/Miguithub/r/releases/tag/e5-direction-v1) | All files above, the feature package and 20,202 rows of predictions, including ties and the initialization block |
