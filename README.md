# BTC direction (high frequency): audited data, volatility, and classifiers

> EN: Research line on BTCUSDT direction forecasting from 113M audited one-second prices: data contracts, EDA, mutual information, LSTM/attention/memory models and a 7-family comparison (LightGBM, Bayesian, mixture of experts, Kronos, futures) under strict temporal splits.

Research on Bitcoin price direction at 10-, 15-, and 30-minute horizons. The workflow starts with audited 1-second data and point-in-time data contracts, then examines volatility and mutual information before comparing models against strong baselines on separate chronological splits.

**Question:** Is there enough signal to predict whether BTC will rise or fall over the next 10, 15, or 30 minutes, using leakage controls and strong baselines?

## Key results

| Stage | Task | Result | Comparator |
|---|---|---|---|
| Data (Dec 2026) | Audit of 1-second BTCUSDT | 113,184,000 rows, zero intervals ≠ 1 s, zero invalid OHLC rows, and zero mismatches between buy plus sell volume and total volume | Fixed SHA-256 hash |
| Movement vs. sign (Oct 2026) | 5-minute classification | BA of 0.623 for **leaving the neutral class**, compared with 0.524 for **direction** | Same design |
| Neural E2 (Dec 2026) | 3 classes, 10-minute horizon, test set | Median LSTM: F1 0.349 / BA 0.353 (120 configurations) | Persistence: 0.394 |
| E3 (Dec 2026) | Binary direction at 600 s, Nov 2026 test set (4,316 cases, 30 days) | Seven families with BA from 0.518 to 0.531. Mixture of experts performs best (F1 0.5305 / BA 0.5306) | Selection and threshold determined using calibration only |
| [R Coverge](experimentos/r_coverge/README.md) | Binary direction at 10, 15 and 30 minutes, Aug–Oct 2026 walk-forward evaluation | Selected KNN ensembles reached balanced accuracies of 0.5141, 0.4983 and 0.5138, respectively | All six log-loss intervals against the selected controls included zero across the binary and three-class tasks |
| [E5](experimentos/e5/README.md) | BTCUSDT direction at 10, 15 and 30 minutes, internal walk-forward evaluation from April to July 2025 | The full model scored 54.01%, 53.25% and 52.29% macro F1 | Changes from the baseline were +0.75, +0.31 and −0.29 percentage points. All three paired 95% intervals included zero. |

```mermaid
xychart-beta
    title "E3 · Test balanced accuracy (binary, 600 s)"
    x-axis ["Experts", "Kronos", "Futures", "LightGBM", "Bayes", "LSTM Fourier", "LSTM info"]
    y-axis "BA" 0.5 --> 0.54
    bar [0.5306, 0.5255, 0.5254, 0.5224, 0.5216, 0.5189, 0.5182]
```

**Interpretation:**
- Predicting whether a move will occur is substantially easier than predicting its direction.
- The median LSTM falls below persistence on the 3-class, 10-minute task.
- On the binary 600-second task, seven distinct model families converge on a weak but consistent signal, with BA around 0.52–0.53.

**Result:** A weak signal appears across seven model families in the E3 test period (BA 0.52–0.53, with 0.50 at chance level). The next step is to confirm it on a later, untouched time block ([E4 design](docs/E4_diseno.md)).

**Stack:** Python · PyTorch · LightGBM · XGBoost · DuckDB · PyArrow · statsmodels · arch · scikit-learn · Kronos-mini (Hugging Face)

## Data

| Field | Value |
|---|---|
| Source | Binance spot BTCUSDT, 1 s, UTC, Apr 2023 → Oct 2026 |
| Size | 113,184,000 rows · 5.49 GB · SHA-256 `b7a6a9c9…5823be7` |
| Contract | `available_at_utc` for every signal and join, with closed 10- and 15-second bars (43 months × 2 frequencies = 86 Parquet files with a manifest) |
| Flow | 8,759,015 rows with zero quote volume, handled with an availability mask to avoid dividing by zero |
| E3 | November 2026 test set from a download made after the reference dataset was compiled |

## Starting point: baseline volatility

The [pre-experimental analysis](docs/volatilidad_base/README.md) (Dec 1, 2026) reports:
- 45% zero returns and kurtosis of 727 at 1 s, falling to 18% and 99 at 10 s;
- monthly GARCH persistence ≈ 1;
- 27 variance regimes.

These results informed three design decisions: use 10-second bars, benchmark against persistence, EWMA, and HAR, and bootstrap by day.

## Workflow: how the research question evolved

| Date (revision) | Stage | Finding |
|---|---|---|
| Oct 14–16, 2026 | **BS, movement, and direction** (`r_v2`→`r_v4`): 5-class ordinal models, decision rules, binary classification, and movement detection | Magnitude is easier to predict than direction, motivating separate estimates of P(movement) and P(up \| movement) (the *hurdle* formulation) |
| Nov 16–24, 2026 | **Four calibrated approaches** (cross-memory, classical hurdle, historical hurdle, and *quantile gate*, with 540 rows across seeds) and **convergence studies** (3,276 baseline rows for majority class, rolling frequency, and persistence at horizons from 5 to 3,600 s) | First systematic set of baselines by horizon |
| Nov 22, 2026 | **Mutual information** (`variables_MI_v3_1`): 2,400 screening rows, 3 folds | The features most often in the top five are distance, r, `ewma_6`, `r_min`, k1 return, and range. They are candidates for ablation. |
| Nov 27, 2026 | **Multi-horizon E1** (`r_v1`) and modular EDA by variable | 1-second pipeline with DuckDB and incremental writes |
| Dec 1, 2026 | Dataset audit and **baseline volatility** | Data contract and working frequency |
| Dec 4–7, 2026 | **Neural E1/E2**: 1,490 rows, including 1,304 LSTM rows, 3 classes at 10 and 15 minutes, purging, and forecast origins spaced at multiples of the horizon | On the 10-minute test, median neural model performance is below persistence, motivating ablations for attention, multiscale features, and FiLM |
| Dec 8, 2026 | **E3**: 14 configurations of seven variants, binary at 600 s | Weak, consistent signal across model families (table below) |
| Dec 9, 2026 | **E4M / E4MC**: final contract, checkpointed feature engineering, and architecture spanning multiple model families | Confirmation protocol on unseen data |

### E3: seven model families on the same chronological split

Training: Jan 2025 → Jun 2026 · selection: Jul–Aug · threshold calibration: Sep–Oct · test: Nov 2026. Forecast origins occur every 10 minutes, with purging at split boundaries. Imputation, winsorization, and scaling are fitted on training data only.

| Variant | Description | F1 | BA |
|---|---|---:|---:|
| Mixture of experts | Momentum-conditioned continuation and reversal, with a learned gate | 0.5305 | 0.5306 |
| Kronos | Frozen Kronos-mini encoder + regularized logistic regression | 0.5245 | 0.5255 |
| Futures | LightGBM + perpetual futures OHLCV and flow, basis, and distribution distances | 0.5253 | 0.5254 |
| LightGBM | Price, flow, risk, and volume | 0.5213 | 0.5224 |
| Dynamic Bayesian | Logistic model with a *random walk* state (Laplace/EKF), evaluated prequentially | 0.5201 | 0.5216 |
| Fourier LSTM | Attention with spectral bias and 3-day/30-day memory | 0.5153 | 0.5189 |
| Information-based LSTM | Attention with JS and overlap biases and distance to remote contexts | 0.5134 | 0.5182 |

The macro F1 interval is calculated with a day-level bootstrap (499 replicates). See [`resultados/e3_comparacion.csv`](resultados/e3_comparacion.csv).

### E4: confirmation
The confirmation protocol (600/900/1800 s horizons, binary and 3-class tasks, embargoed splits, a code-locked holdout, and E4M and E4MC architectures) is documented in [`docs/E4_diseno.md`](docs/E4_diseno.md).

## Repository structure

| Folder or file | Purpose |
|---|---|
| `data_pipeline/` | Build the 2023–2026 1-second Parquet file and merge monthly files |
| `eda/` | Modular EDA: general preparation, six per-variable analyses, and consolidation |
| `notebooks/r_v1.ipynb` | Multi-horizon E1 |
| `notebooks/r_converge.ipynb` | Distribution analysis and convergence experiments |
| [`experimentos/r_coverge/`](experimentos/r_coverge/README.md) | KNN study with 143 individual kernels, combinations of up to five, seven controls and [642 executed notebooks](https://github.com/Miguithub/r/releases/tag/r-coverge-knn-v1) |
| [`experimentos/e5/`](experimentos/e5/README.md) | Five cumulative model changes, [CPU notebook](experimentos/e5/E5_walk_forward.ipynb), [results](experimentos/e5/results/metrics.csv) and [two English video summaries](experimentos/e5/README.md#video-summaries) |
| `notebooks/mem_cruzada_v3_2.ipynb` | Four calibrated approaches and cross-memory |
| `notebooks/variables_MI_v3_1.ipynb` | Mutual information, lagged dependence, and conditional dependence |
| `notebooks/direccion_complemento.ipynb` | Recurrent, econometric, and historical baselines |
| `experimentos/e1_e2/` · `experimentos/e3/` · `experimentos/e4/` | Notebooks for E1/E2, E3 (seven variants), and E4 (engineering, preliminary tests, E4M, and E4MC) |
| `direccion_btc_v1/` | Price direction at 5, 10, and 15 s and E1/E2 source code (`e1_e2.py`) |
| `results/` | Archived GARCH summaries (Original and Close) |
| `resultados/` | E2 and E3 tables |
| `docs/volatilidad_base/` | Summary of the pre-experimental analysis |
| `docs/E4_diseno.md` | E4 confirmation protocol |

## Reproduction

For the five-stage direction study, follow the [E5 reproduction guide](experimentos/e5/README.md#reproduction). For the nearest-neighbor study, follow the [R Coverge instructions](experimentos/r_coverge/README.md#reproduction). The steps below cover the earlier experiments.

1. `pip install -r requirements.txt` (use a Colab GPU for PyTorch).
2. Prepare `BTCUSDT-1s-merged-2023-04-to-2026-10.parquet` with `data_pipeline/BTC_1s_2023_2026.ipynb` and verify the SHA-256 hash.
3. For EDA, run `eda/01_Preparacion_general.ipynb`, then the six `02_*.ipynb` notebooks, followed by `03_General_resultados.ipynb`.
4. For the experiments, open the selected notebook, review its configuration (source, horizon, target, and switches), and run the cells in order. For E1/E2, also check the input and output paths in the configuration cell against your current Drive layout.

## Branches

| Branch | Contents |
|---|---|
| `main` | Data, EDA, E1–E5 experiments, and results |
| `bs-oct2026` | October 2026 experiments (`r_v2`–`r_v4`): movement vs. direction |

## Limitations

- The November 2026 test set has already been used in E3. A later, untouched block is reserved for final confirmation.
- Choosing among 14 configurations introduces selection bias, which day-level intervals do not correct.
- The stages use different populations, labels, and timing conventions, so the metrics cannot be interpreted as a single performance trend.
- Kronos is used as a frozen encoder without fine-tuning. The futures variant does not include funding, open interest, or liquidations.
