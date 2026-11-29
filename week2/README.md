# Week 2: Forecasting and calibration

[Previous: Week 1](../week1/README.md) | [Project home](../README.md) | [Next: Week 3](../week3/README.md)

**Goal:** build the shared forecasting pipeline and produce preliminary Gaussian and Split Conformal results.

**Tasks (shared; owners rotate)**
- [ ] Implement and review the seasonal-naive forecaster (daily period) and the LightGBM forecaster with past-only lags
  (`models.py`). Check that no feature uses future information.
- [ ] Choose LightGBM `n_estimators` on **validation** data only; keep all other settings in `config.py`.
- [ ] Compute calibration residuals, the bias `b`, and the shared scores `|e - b|`; build Gaussian and Split Conformal
  intervals on the same forecasts and test timestamps.
- [ ] Check the Gaussian assumptions with the residual histogram and Q-Q plot.
- [ ] Compute MAE, RMSE, coverage, width, interval score and rolling coverage with a clear warm-up.
- [ ] Run the natural chronological holdout on ETTh1 (and Appliances if time allows), over the rolling origins.
- [ ] Discuss why Split Conformal may under- or over-cover on a real time series.

**Mid-term submission (end of Week 2)**
- One **2-3 page progress report PDF**: question, data, methods so far, preliminary results with their limits, plan.
- One **working Colab notebook** with preliminary results (research mode runs top to bottom on ETTh1).

**Done when:** all methods use identical forecasts and timestamps, leakage tests pass, and the mid-term files are submitted.

**Papers**
1. Tibshirani, Barber, Candes and Ramdas, *Conformal Prediction Under Covariate Shift*
   ([arXiv 1904.06019](https://arxiv.org/abs/1904.06019)). Read the introduction and Section 2 to see why exchangeability fails.
2. Re-read Angelopoulos and Bates, Part 2, on calibration and what coverage means in practice.

**Videos (search links; pick the best match)**
1. [Hyndman: forecasting principles and prediction intervals](https://www.youtube.com/results?search_query=Rob+Hyndman+forecasting+prediction+intervals+lecture)
2. [Walk-forward validation for time series](https://www.youtube.com/results?search_query=walk+forward+validation+time+series+cross+validation)
3. [LightGBM time-series forecasting with lag features](https://www.youtube.com/results?search_query=LightGBM+time+series+forecasting+lag+features)
4. [Seasonal naive forecast baseline](https://www.youtube.com/results?search_query=seasonal+naive+forecast+baseline+time+series)
