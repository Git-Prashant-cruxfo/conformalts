# Week 1: Research foundations and data

[Project home](../README.md) | [Next: Week 2](../week2/README.md)

**Goal:** the whole team understands why split conformal prediction works, why time series can break it, and has a
leakage-free chronological data pipeline plus a first Split Conformal implementation.

**Tasks (shared; owners rotate)**
- [ ] Clone the repo, install `requirements.txt`, run `python -m pytest`, and open the Colab notebook once.
- [ ] Read the Week 1 papers and meet to discuss them: why the `(n+1)` correction, what exchangeability means, and
  what "marginal coverage" does and does not promise.
- [ ] Load ETTh1 with the strict loader (`conformalts.datasets.load_dataset`); inspect timestamps, frequency, missing
  values and the target `OT`. Remember it is transformer temperature, not electricity consumption.
- [ ] Understand chronological splitting and rolling origins (`rolling_origins`); explain why random splits leak.
- [ ] Review the Split Conformal and Gaussian code in `conformal.py`, including the case where the rank exceeds the
  calibration size (radius `+inf`).
- [ ] Run a synthetic exchangeable experiment (coverage near 90%), then a synthetic autocorrelated and shifted one,
  and describe what changes.

**Done when:** every member can explain the finite-sample rank correction and the leakage rules, the data checks run
on ETTh1, and one reproducible synthetic experiment reports nominal versus empirical coverage.

**Papers**
1. Angelopoulos and Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*
   ([arXiv 2107.07511](https://arxiv.org/abs/2107.07511)). Read Parts 1 and 2.
2. Shafer and Vovk, *A Tutorial on Conformal Prediction* ([arXiv 0706.3188](https://arxiv.org/abs/0706.3188), JMLR 2008).
   Read Sections 1 and 2.

**Videos (search links; pick the best match)**
1. [MIT 6.041: probability, laws of large numbers, inequalities](https://www.youtube.com/results?search_query=MIT+6.041+probability+law+of+large+numbers+lecture)
2. [StatQuest: quantiles and percentiles](https://www.youtube.com/results?search_query=StatQuest+quantiles+and+percentiles)
3. [Conformal prediction tutorial (Angelopoulos)](https://www.youtube.com/results?search_query=Anastasios+Angelopoulos+conformal+prediction+tutorial)
4. [Exchangeability explained](https://www.youtube.com/results?search_query=exchangeability+vs+iid+statistics+explained)

**Checkpoint:** data checks, chronological splits and Split Conformal intervals run on a small synthetic series.
