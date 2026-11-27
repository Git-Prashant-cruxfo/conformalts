# Week 3: Distribution shift

[Previous: Week 2](../week2/README.md) | [Project home](../README.md) | [Next: Week 4](../week4/README.md)

**Goal:** implement the methods designed for drifting data and test whether they fix the coverage problem from Week 2.

**Tasks**
- [ ] Implement **Adaptive Conformal Inference (ACI)**: after each step, update the working error level alpha_t using whether the last interval covered. Try several step sizes gamma.
- [ ] Implement **EnbPI** (ensemble batch prediction intervals): bootstrap an ensemble, use out-of-bag residuals, update residuals online.
- [ ] Run all methods (Gaussian, split conformal, CQR, ACI, EnbPI) on every dataset, using at least 3 forecasters (e.g. ARIMA, LightGBM, LSTM).
- [ ] Produce the **main results table** (coverage, width, interval score per method, dataset, model) and rolling-coverage plots.
- [ ] Experiment: inject a synthetic shift (a sudden level change at a known time) and measure how fast each method recovers.

**Done when:** you can show a plot where split conformal loses coverage after the shift and ACI recovers, and explain the mechanism in one paragraph.

**Papers (3; read two carefully, skim the third)**
1. Gibbs and Candes, *Adaptive Conformal Inference Under Distribution Shift* ([arXiv 2106.00170](https://arxiv.org/abs/2106.00170), NeurIPS 2021). Main text about 10 pages.
2. Xu and Xie, *Conformal Prediction Interval for Dynamic Time-Series* ([arXiv 2010.09107](https://arxiv.org/abs/2010.09107), ICML 2021).
3. Skim: Zaffran et al., *Adaptive Conformal Predictions for Time Series* ([arXiv 2202.07282](https://arxiv.org/abs/2202.07282), ICML 2022), for the idea of tuning gamma online.

**Videos (6)**
1. [Adaptive conformal inference talk (Gibbs / Candes)](https://www.youtube.com/results?search_query=adaptive+conformal+inference+distribution+shift+Gibbs+Candes+talk)
2. [Conformal prediction for time series (Zaffran)](https://www.youtube.com/results?search_query=Margaux+Zaffran+conformal+prediction+time+series)
3. [StatQuest: Bootstrapping](https://www.youtube.com/results?search_query=StatQuest+bootstrapping)
4. [Distribution shift and concept drift explained](https://www.youtube.com/results?search_query=distribution+shift+concept+drift+machine+learning+lecture)
5. [StatQuest: LSTM in PyTorch](https://www.youtube.com/results?search_query=StatQuest+LSTM+PyTorch)
6. [Online learning and regret intro](https://www.youtube.com/results?search_query=online+learning+regret+introduction+lecture)

**Checkpoint (day 4):** ACI runs on at least one dataset and one forecaster. If the full grid is too large, cut to 2 datasets x 2 models.
