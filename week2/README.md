# Week 2: Gaussian baseline and split conformal

[Previous: Week 1](../week1/README.md) | [Project home](../README.md) | [Next: Week 3](../week3/README.md)

**Goal:** compare a conventional residual interval with fixed split conformal using chronological backtesting.

**Tasks**
- [ ] Fit the LightGBM lag-feature forecaster using only observations before each evaluation segment.
- [ ] Estimate residual bias and sample standard deviation on a separate chronological calibration segment; construct Gaussian intervals.
- [ ] Construct split-conformal intervals from the same calibration predictions and residuals.
- [ ] Report coverage, mean width, and interval score at a stated nominal level.
- [ ] Plot rolling coverage and discuss where temporal dependence or drift affects the exchangeability assumption.

**Done when:** a leakage-checked baseline table and rolling-coverage plot can be reproduced.

**Papers**
1. Angelopoulos and Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* ([arXiv 2107.07511](https://arxiv.org/abs/2107.07511)); review split conformal calibration.
2. Tibshirani, Barber, Candes and Ramdas, *Conformal Prediction Under Covariate Shift* ([arXiv 1904.06019](https://arxiv.org/abs/1904.06019)). Read the introduction and Section 2 for the role of distribution shift.

**Videos**
1. [Hyndman: forecasting principles and prediction intervals](https://www.youtube.com/results?search_query=Rob+Hyndman+forecasting+prediction+intervals+lecture)
2. [Walk-forward validation for time series](https://www.youtube.com/results?search_query=walk+forward+validation+time+series+cross+validation)

**Checkpoint:** produce the first comparison table, including the nominal coverage level and calibration sample size.
