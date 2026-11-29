# Week 2: Forecasting and calibration

[Previous: Week 1](../week1/README.md) | [Project home](../README.md) | [Next: Week 3](../week3/README.md) | [Week 2 papers and videos](../RESOURCES.md#week-2-forecasting-and-calibration)

**Goal:** build the shared forecasting pipeline and produce preliminary Gaussian and Split Conformal results.

**Tasks (shared; owners rotate)**
- [ ] Implement and review the seasonal-naive forecaster (daily period) and the LightGBM forecaster with past-only lags
  (`models.py`). Check that no feature uses future information.
- [ ] Choose LightGBM `n_estimators` on the **first half of validation**; use the later half only for the separate bias estimate. Keep all other settings in `config.py`.
- [ ] Estimate and freeze bias `b` on the dedicated bias block; then compute untouched calibration residuals and scores `|e - b|`; build Gaussian and Split Conformal
  intervals on the same forecasts and test timestamps.
- [ ] Check the Gaussian assumptions with the residual histogram and Q-Q plot.
- [ ] Compute MAE, RMSE, coverage, width, interval score and rolling coverage with a clear warm-up.
- [ ] Run the natural chronological holdout on ETTh1 (and Appliances if time allows), over the rolling origins.
- [ ] Discuss in the chat why Split Conformal may under- or over-cover on a real time series.

**Mid-term submission (end of Week 2)**
- One **2-3 page progress report PDF**: question, data, methods so far, preliminary results with their limits, plan.
- One **working Colab notebook** with preliminary results (research mode runs top to bottom on ETTh1).

**Done when:** all methods use identical forecasts and timestamps, leakage tests pass, and the mid-term files are submitted.
