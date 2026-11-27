# Week 1: Probability foundations and baseline

[Project home](../README.md) | [Next: Week 2](../week2/README.md)

**Goal:** understand finite-sample conformal calibration and establish a leakage-free forecasting protocol.

**Tasks**
- [ ] Read the probability and conformal references below.
- [ ] Validate timestamps, regular frequency, target values, and chronological train/calibration/test splits.
- [ ] Build lag features and a one-step forecasting baseline.
- [ ] Implement split conformal with the finite-sample `(n + 1)` rank correction.
- [ ] Check empirical coverage on synthetic exchangeable data and explain why time-series dependence can invalidate the exchangeability assumption.

**Done when:** one reproducible experiment reports nominal and empirical coverage without using test outcomes during calibration.

**Papers**
1. Angelopoulos and Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* ([arXiv 2107.07511](https://arxiv.org/abs/2107.07511)). Read Parts 1 and 2.
2. Shafer and Vovk, *A Tutorial on Conformal Prediction* ([arXiv 0706.3188](https://arxiv.org/abs/0706.3188), JMLR 2008). Read Sections 1 and 2.

**Videos**
1. [MIT 6.041: probability, laws of large numbers and inequalities](https://www.youtube.com/results?search_query=MIT+6.041+probability+law+of+large+numbers+lecture)
2. [StatQuest: quantiles and percentiles](https://www.youtube.com/results?search_query=StatQuest+quantiles+and+percentiles)
3. [Angelopoulos: conformal prediction tutorial](https://www.youtube.com/results?search_query=Anastasios+Angelopoulos+conformal+prediction+tutorial)

**Checkpoint:** data checks, forecasting baseline, and split-conformal intervals run on a small synthetic series.
