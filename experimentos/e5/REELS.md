# E5 video captions and transcripts

Each silent clip runs for 18.7 seconds. The charts compare BTCUSDT price direction forecasts on the same three internal walk-forward blocks from April 16 through July 30, 2025. Macro F1 gives equal weight to the F1 scores for up and down moves. Exact ties are excluded. The figures describe classification performance, with no estimate of trading returns.

## 01 · Which model scored highest?

**Video file** `01_btc_forecast_horizons.mp4`

### Post copy

Would you pick the same Bitcoin forecasting model for 10, 15 and 30 minutes ahead? We tested five cumulative changes. The highest macro F1 came from the price and order flow stage at 10 minutes, the ensemble at 15 minutes and the original baseline at 30 minutes. Those rankings describe one historical window. We still need fresh data to test whether they hold up.

### On-screen transcript

| Seconds | Text and charts |
|---|---|
| 0.0–3.4 | Bitcoin. Up or down? Which model scored highest? Five changes to one baseline. Three forecast horizons. |
| 3.4–7.1 | 10 minutes ahead. Highest macro F1 of 54.54%. Price vs. order flow, step 2. The baseline scored 53.26%. |
| 7.1–10.8 | 15 minutes ahead. Highest macro F1 of 53.70%. Model ensemble, step 4. The baseline scored 52.94%. |
| 10.8–14.5 | 30 minutes ahead. Highest macro F1 of 52.58%. Original baseline. All five stages scored lower. |
| 14.5–18.7 | The leader changed with the horizon. These historical scores need a test on fresh data. |

The three line charts follow the same sequence. The baseline uses individual features, interactions and controls. The next steps add volatility specialists, price and order flow divergence, agreement across timescales, an ensemble and an adaptive decision threshold.

| Forecast | Baseline | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
|---|---:|---:|---:|---:|---:|---:|
| 10 min | 53.26% | 54.00% | 54.54% | 53.72% | 54.42% | 54.01% |
| 15 min | 52.94% | 52.55% | 53.44% | 52.58% | 53.70% | 53.25% |
| 30 min | 52.58% | 52.28% | 52.42% | 52.30% | 51.98% | 52.29% |

## 02 · Did all five changes help?

**Video file** `02_btc_model_uncertainty.mp4`

### Post copy

Our full Bitcoin direction model gained 0.75 percentage points in macro F1 at 10 minutes and 0.31 at 15 minutes. At 30 minutes, it lost 0.29 points. All three 95% confidence intervals included zero. These results leave the size and direction of any lasting improvement uncertain.

### On-screen transcript

| Seconds | Text and charts |
|---|---|
| 0.0–4.3 | Bitcoin direction forecasts. Did all five changes help? The full model beat the baseline at 10 minutes by 0.75 percentage points in macro F1. How certain is it? |
| 4.3–8.5 | Two gains. One decline. At 10 minutes, 53.26% to 54.01%. At 15 minutes, 52.94% to 53.25%. At 30 minutes, 52.58% to 52.29%. Every pair uses the same dates and excludes flat returns. |
| 8.5–13.9 | 95% confidence intervals. All three ranges include zero. The dots show each change. The bars show its uncertainty. |
| 13.9–18.7 | The next test needs fresh data. One setup block and three scored blocks. We tested on later dates within the training period. The final holdout stayed closed. |

Changes below use unrounded scores. The 95% intervals come from 5,000 paired bootstrap draws of blocks containing up to 48 half-hour forecast times.

| Forecast | Change in macro F1, percentage points | 95% interval, percentage points |
|---|---:|---:|
| 10 min | +0.75 | −0.38 to +1.87 |
| 15 min | +0.31 | −0.66 to +1.28 |
| 30 min | −0.29 | −1.36 to +0.71 |
