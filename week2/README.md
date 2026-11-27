# Week 2: Forecasting baselines

[Previous: Week 1](../week1/README.md) | [Project home](../README.md) | [Next: Week 3](../week3/README.md)

**Goal:** build real forecasters, then wrap them with conformal intervals and see what breaks.

**Tasks**
- [ ] Baselines: naive, seasonal naive, ARIMA or ETS (statsmodels), LightGBM with lag and calendar features.
- [ ] Add quantile models: LightGBM quantile objective and a small PyTorch model trained with pinball loss.
- [ ] Implement **Conformalized Quantile Regression (CQR)** from scratch.
- [ ] Compare on your dataset: Gaussian interval (mean plus 1.645 sigma), split conformal, CQR. Report coverage, width, interval score.
- [ ] Plot **rolling coverage** and find where the guarantee fails.

**Done when:** you have a results table and you can say *why* conformal coverage drops on your time series (hint: exchangeability).

**Papers (2)**
1. Romano, Patterson and Candes, *Conformalized Quantile Regression* ([arXiv 1905.03222](https://arxiv.org/abs/1905.03222), NeurIPS 2019). Main text is about 10 pages. Skip the appendix on the first pass.
2. Tibshirani, Barber, Candes and Ramdas, *Conformal Prediction Under Covariate Shift* ([arXiv 1904.06019](https://arxiv.org/abs/1904.06019)). Read the introduction and Section 2 only.

**Videos (5)**
1. [Hyndman: Forecasting principles and prediction intervals](https://www.youtube.com/results?search_query=Rob+Hyndman+forecasting+prediction+intervals+lecture)
2. [StatQuest: Quantile regression](https://www.youtube.com/results?search_query=StatQuest+quantile+regression)
3. [Pinball loss / quantile loss explained](https://www.youtube.com/results?search_query=pinball+loss+quantile+loss+explained)
4. [ARIMA time series explained (ritvikmath)](https://www.youtube.com/results?search_query=ritvikmath+ARIMA+time+series)
5. [LightGBM quantile regression for forecasting](https://www.youtube.com/results?search_query=LightGBM+quantile+regression+time+series+forecasting)

**Mid-term report (end of Week 2):** submit one report covering your baselines, CQR results and rolling-coverage findings so far.
