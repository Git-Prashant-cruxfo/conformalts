# Metrics and definitions

All numbers are **empirical measurements**, not mathematical guarantees.

## Interval construction (separate bias and calibration blocks)

Let `e_bias` be residuals from a dedicated chronological bias-estimation block that is earlier than, and
disjoint from, the conformal-calibration block. Freeze `b = mean(e_bias)` before looking at calibration scores.
For calibration residuals `e_cal,i = y_i - yhat_i`, use `score_i = |e_cal,i - b|` and interval centre
`yhat + b`. The same frozen `b` is used by Gaussian, Split Conformal and ACI. The calibration block therefore
estimates scale / conformity scores; it does not estimate its own centring value.

For the benchmark experiment, the configured validation block is split chronologically in half: the first half
selects LightGBM `n_estimators`, and the second half estimates bias. In CSV mode, the default proportions are
60% train, 10% bias estimation, 15% calibration and 15% historical replay.

* **Gaussian:** `centre +/- z_{1-alpha/2} * sd(e_i - b)` (sample sd, `ddof = 1`).
* **Split Conformal:** radius = `rank`-th smallest score, `rank = ceil((n_cal + 1)(1 - alpha))`. If `rank > n_cal` the
  radius is `+inf` (never silently clipped). Its usual marginal finite-sample statement requires exchangeability
  of the calibration and future conformity scores conditional on the fitted forecaster and frozen bias. The
  earlier bias block removes reuse of calibration data for centring; it does **not** make a dependent time series
  exchangeable or restore the guarantee under the shift experiments.
* **ACI:** fixed scores; `alpha_{t+1} = alpha_t + gamma (alpha - miss_t)`, projected onto
  `[1/(n_cal+1), n_cal/(n_cal+1)]`. The boundary-hit rate (share of updates where the projection binds) is recorded.

## Point forecasts

MAE and RMSE for seasonal naive (`yhat_t = y_{t-m}`) and LightGBM.

## Interval metrics

| Metric | Definition |
|---|---|
| Empirical coverage | fraction of test targets inside their interval |
| Mean width | average `upper - lower` |
| Winkler interval score | `width + (2/alpha)(lower - y)+ + (2/alpha)(y - upper)+`, averaged; lower is better |
| Rolling coverage | trailing window of one day (24 for ETTh1, 144 for Appliances); the first `window - 1` entries are NaN (warm-up) |
| Pre / post-shift coverage and width | before and after the change point |
| Post-shift coverage deficit | `(1 - alpha) - post-shift coverage` (positive = under-coverage) |
| Width-inflation ratio | post-shift mean width / pre-shift mean width |
| Cumulative excess misses | sum over post-shift steps of `(miss_t - alpha)` |
| Recovery time | see below |

## Recovery time (defined before the experiments)

From the shift point, find the first step at which trailing one-day coverage is **outside** the 85-95% band (the
departure). Recovery time is the number of observations from the shift point to the first later step back **inside**
the band. It is 0 if coverage never leaves the band, and reported as "did not recover" if it leaves and does not return
within the evaluation horizon. With a 24-step window, coverage moves in steps of 1/24, so the band contains only 21/24
and 22/24: treat recovery time as a coarse descriptive diagnostic, not a guarantee. For the natural scenario (no shift) it
is not reported.

## Shifts (test stream only, from the change point; training-only statistics)

* Level: add `0.5 * sd_train` or `1.0 * sd_train`.
* Scale: `mean_train + k (y - mean_train)` for `k` in {1.5, 2.0}.
* The shifted observation enters the lag history only after its forecast and interval are recorded.

## Reporting

Per-origin rows are saved; summaries give mean and standard deviation across origins. Three origins do not support
significance claims. Do not select gamma, lags or shift sizes using test results.
