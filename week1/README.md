# Week 1: Statistical foundations and conformal prediction

[Project home](../README.md) | [Next: Week 2](../week2/README.md) | [Week 1 papers and videos](../RESOURCES.md#week-1-statistical-foundations-and-conformal-prediction)

**Goal:** the whole group understands why split conformal prediction works, why time series can break it, and has a
leakage-free chronological data pipeline plus a first Split Conformal implementation. No prior time-series forecasting
experience is assumed: the time-series basics (trend, seasonality, autocorrelation, chronological splitting) are
introduced this week.

**Tasks (shared; owners rotate)**
- [ ] Clone the repo, install `requirements.txt`, run `python -m pytest`, and open the Colab notebook once.
- [ ] Study the Week 1 papers and videos, and discuss in the shared project chat: why the `(n+1)` correction, what
  exchangeability means, and what "marginal coverage" does and does not promise.
- [ ] Load ETTh1 with the strict loader (`conformalts.datasets.load_dataset`); inspect timestamps, frequency, missing
  values and the target `OT`. Remember it is transformer temperature, not electricity consumption.
- [ ] Understand chronological splitting and rolling origins (`rolling_origins`); explain why random splits leak.
- [ ] Review the Split Conformal and Gaussian code in `conformal.py`, including the case where the rank exceeds the
  calibration size (radius `+inf`).
- [ ] Run a synthetic exchangeable experiment (coverage near 90%), then a synthetic autocorrelated and shifted one,
  and describe what changes.

**Done when:** every member can explain the finite-sample rank correction and the leakage rules, the data checks run
on ETTh1, and one reproducible synthetic experiment reports nominal versus empirical coverage.

**Checkpoint:** data checks, chronological splits and Split Conformal intervals run on a small synthetic series.
