# Week 1: Foundations of Time-Series Forecasting and Conformal Prediction

[Project home](../README.md) | [Next: Week 2](../week2/README.md) | [All weeks index](../RESOURCES.md)

**Research objective:** Understand what ConformalTS investigates, why standard prediction intervals break when observations
depend on the past or shift over time, and how our chronological calibration pipeline constructs Split Conformal intervals
without data leakage.

**Time budget:** ~8 hours for core readings, videos, notebook exercise and asynchronous discussion (plus ~1.5 hours optional
supplementary material). No prior time-series forecasting or conformal prediction background is assumed; Python, NumPy,
Pandas and basic probability are enough.

---

## Learning objectives

By the end of Week 1, every mentee should be able to explain:

1. What a time series is and how regular sampling frequencies work.
2. What one-step-ahead forecasting means.
3. What a forecast residual is (`e_t = y_t - yhat_t`).
4. The difference between a point forecast and a prediction interval.
5. What 90% nominal coverage (`alpha = 0.10`) means.
6. Why interval width matters alongside empirical coverage.
7. What quantiles are and how conformal prediction turns scores into interval radii.
8. What exchangeability means.
9. How Split Conformal Prediction constructs an interval step by step.
10. Why the finite-sample rank uses the `(n + 1)` correction (`ceil((n_cal + 1)(1 - alpha))`).
11. What marginal coverage means (and what it does not guarantee at an individual timestamp).
12. Why temporal dependence and distribution shift can invalidate exchangeability-based coverage arguments.
13. Why chronological splitting is mandatory in time-series evaluation.
14. How information leakage occurs in time-series pipelines and how to spot it.

---

## Teaching guide

### Chapter 1 — Understanding the research problem

A point forecaster predicts a single number `yhat_t` for the next time step, such as tomorrow's oil temperature or the next
10-minute electricity reading. That single number gives no indication of uncertainty: a forecast of `25.0 °C` could mean
`25.0 +/- 0.5 °C` on a calm day or `25.0 +/- 8.0 °C` during unstable operation. A **prediction interval** `[lower_t, upper_t]`
accompanies the point forecast with a range intended to contain the true future value `y_t` at a chosen **nominal coverage**
rate—here `90%` (`alpha = 0.10`).

ConformalTS compares three ways to build one-step-ahead prediction intervals around the **same** LightGBM point forecasts:

1. **Gaussian residual intervals:** assume residuals `e_i - b` are roughly normal and stationary, and multiply their sample
   standard deviation by `z_{0.95}`.
2. **Split Conformal Prediction:** make no Gaussian shape assumption; instead take an empirical order statistic of past
   absolute residuals from a separate calibration block.
3. **Adaptive Conformal Inference (ACI):** keep the calibration scores fixed, but adjust the working miscoverage level
   `alpha_t` online after each outcome is observed so the interval can widen or narrow when the data shifts. (We study the
   full ACI mechanism in [Week 3](../week3/README.md).)

**Primary research question:** *How do Gaussian residual intervals, Split Conformal Prediction and Adaptive Conformal
Inference compare in coverage, interval efficiency and adaptation behaviour when time-series data experiences temporal
dependence and distribution shifts?*

### Chapter 2 — Time-series foundations

A **time series** is a sequence of observations `y_1, y_2, ..., y_T` recorded in chronological order at timestamps
`t_1 < t_2 < ... < t_T`. In this project both benchmark series have a regular **sampling frequency** (every `1 hour` for
ETTh1, every `10 minutes` for Appliances).

Key patterns to recognise:

* **Trend:** a slow upward or downward drift over long spans (e.g., seasonal warming across months).
* **Seasonality:** repeating cycles at a fixed period `m` (e.g., `m = 24` hours per day on hourly data; `m = 144` steps per
  day on 10-minute data).
* **Autocorrelation:** today's value correlates with recent past values (`y_{t-1}, y_{t-2}, ...`).
* **Lagged observations & one-step-ahead forecasting:** to predict `y_t` just before time `t` arrives, the model may only
  read **lagged** past observations such as `(y_{t-1}, y_{t-2}, y_{t-24})`. For example, if hourly temperatures at
  `09:00, 10:00, 11:00` are `21.0, 21.8, 22.4 °C`, a one-step forecast for `12:00` can use `22.4` (`lag 1`), `21.8` (`lag 2`),
  and yesterday's `12:00` reading (`lag 24`), but never `12:00` itself or `13:00`.

**Why random splitting leaks:** shuffling rows randomly mixes future observations into the training set. Because adjacent
hours are strongly autocorrelated, a model trained on `11:00` and `13:00` can almost interpolate `12:00`, making errors look
artificially tiny. In ConformalTS every split is strictly chronological:

```text
Train  -->  Model selection  -->  Bias estimation  -->  Calibration  -->  Test
```

To avoid basing conclusions on one lucky or unlucky time window, ConformalTS evaluates **three chronological rolling origins**
(`src/conformalts/data.py: rolling_origins`), shifting the entire five-block window forward across the series so the final
origin ends at the last observation.

### Chapter 3 — Probability and prediction intervals

Let `y_1, ..., y_n` be numeric observations. Recall:

* **Mean and standard deviation:** `mean = (1/n) sum(y_i)` measures centre; sample SD `s = sqrt((1/(n-1)) sum((y_i - mean)^2))`
  measures spread around the mean.
* **Quantiles and percentiles:** the `p`-quantile (or `100p`-th percentile) is a threshold with roughly fraction `p` of
  values at or below it. For example, the `0.90`-quantile of 10 sorted positive numbers `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]`
  is around `9`.
* **Residuals and errors:** `e_t = y_t - yhat_t`. Positive `e_t` means the forecast under-predicted; negative `e_t` means it
  over-predicted.
* **Confidence interval vs. prediction interval:** a confidence interval targets a fixed unknown parameter (such as a mean);
  a **prediction interval** targets a *new random observation* `y_t`, so it must account for observation noise and is wider.
* **Empirical coverage vs. nominal coverage:** nominal coverage is our target `1 - alpha = 0.90` (`90%`). On a test stream of
  length `N`, empirical coverage is:

  `Coverage = fraction of observations for which lower <= actual <= upper`

* **Width and Winkler interval score:** a useless interval `[-1e9, +1e9]` gets 100% coverage! We therefore measure **mean
  width** (`mean(upper - lower)`) and the **Winkler interval score**:

  `score_t = (upper_t - lower_t) + (2 / alpha) * max(lower_t - y_t, 0) + (2 / alpha) * max(y_t - upper_t, 0)`

  which rewards narrow intervals and penalises misses proportionally to distance outside the bounds (lower is better).

**Small numerical example:** Suppose `alpha = 0.10` (`2/alpha = 20`) and over 5 test steps our intervals are all `[8.0, 12.0]`
(width `4.0`) while the actual values are `[9.0, 10.5, 11.8, 12.5, 8.2]`. Four targets fall inside (`9.0, 10.5, 11.8, 8.2`),
one misses above by `0.5` (`12.5 > 12.0`). Empirical coverage is `4 / 5 = 0.80` (80%), mean width is `4.0`, and mean
interval score is `(4 + 4 + 4 + (4 + 20 * 0.5) + 4) / 5 = 30 / 5 = 6.0`.

### Chapter 4 — Conformal Prediction from first principles

Split Conformal Prediction builds distribution-free intervals around any point forecaster in six steps:

1. **Fit** a point forecaster `f` on the **Training** block (and tune hyperparameters on Model selection).
2. **Forecast** on the untouched **Calibration** block (`n_cal` observations) without peeking at test data.
3. **Compute calibration residuals** `e_cal,i = y_i - yhat_i`.
4. **Convert to nonconformity scores** measuring how unusual each calibration point was: `score_i = |e_cal,i - b|` (using
   the frozen bias `b` described in Chapter 5).
5. **Select the finite-sample rank** for miscoverage `alpha = 0.10`:

   `k = ceil((n_cal + 1) * (1 - alpha))`

   Sort scores `s_(1) <= s_(2) <= ... <= s_(n_cal)`. If `k <= n_cal`, the radius is `q = s_(k)`. If `k > n_cal` (for example,
   `n_cal = 8` at `alpha = 0.10` gives `ceil(9 * 0.9) = 9 > 8`), `src/conformalts/conformal.py` returns `+inf` rather than
   silently clipping to `s_(n_cal)`.
6. **Construct intervals** for each test forecast: `[yhat_t + b - q, yhat_t + b + q]`.

**Why `(n_cal + 1)` and what exchangeability means:** If the calibration scores `S_1, ..., S_{n_cal}` and a new test score
`S_test` are **exchangeable**—roughly, any ordering of those `n_cal + 1` scores is equally likely—then `S_test` is equally
likely to fall in any of the `n_cal + 1` rank slots, giving `P(S_test <= s_(k)) >= k / (n_cal + 1) >= 1 - alpha`. This is a
**marginal coverage** statement (averaged over calibration and test draws together), *not* a guarantee conditioned on today's
specific timestamp or weather. In real time series, autocorrelation and distribution shifts break exchangeability, which is
why ConformalTS measures empirical coverage rather than assuming the theoretical guarantee automatically holds.

### Chapter 5 — The calibration design used in this project

In `src/conformalts/conformal.py` and `src/conformalts/experiments.py`, three distinct post-training blocks work together:

1. **Bias-estimation block (`origin["bias"]`):** comes *chronologically before* calibration. Here we compute and freeze one
   scalar bias correction:

   `b = mean(e_bias)` where `e_bias,j = y_j - yhat_j`

2. **Calibration block (`origin["cal"]`):** completely untouched while estimating `b`. Using the frozen `b`, we compute:

   `score_i = |e_cal,i - b|`

   and use these scores to set the Split Conformal radius (and `sd(e_cal - b)` for Gaussian intervals).
3. **Test block (`origin["test"]`):** intervals are centred at `yhat_t + b` and evaluated against `y_t`.

**Why this separation matters mathematically:** If we estimated `b = mean(e_cal)` from the *same* calibration residuals used to
compute `|e_cal,i - b|`, every score would depend on every other residual through `b`, shrinking in-sample calibration scores
slightly and breaking the clean calibration symmetry. Estimating `b` on an earlier disjoint block keeps calibration residuals
untouched for scale/score estimation (though it still does not remove temporal dependence across time).

### Chapter 6 — Understanding the datasets

* **Primary dataset — ETTh1 (`etth1`):** Electricity Transformer Temperature (`OT`, oil temperature in degrees Celsius),
  sampled **hourly** for `17,420` observations (`2016-07-01` to `2018-06-26`). Important: `OT` is **transformer oil
  temperature**, *not* electricity consumption. The original CSV contains six power-load columns that ConformalTS
  deliberately ignores so the study stays strictly univariate.
* **Second domain — UCI Appliances Energy (`appliances`):** household appliance energy consumption (`Appliances`, in Wh),
  sampled every **10 minutes** (`19,735` observations). We inspect ETTh1 first in Weeks 1–3 and run the full cross-domain
  comparison in [Week 4](../week4/README.md).

**Dataset-inspection checklist:** confirm (1) timestamp column parses cleanly with no duplicates or gaps, (2) frequency is
hourly (`h`), (3) target column `OT` has no missing or infinite values, (4) row count is `17,420`, and (5) `date` and `OT`
are the only columns retained.

---

## Week 1 resources (follow in order)

### Videos

Start with the **Core** recordings (use `1.5×` playback if comfortable); **Supplementary** videos are optional refreshers.

| Order | Video (direct link) | Speaker / channel | Full runtime | Watch | Why it is included | Priority |
|---:|---|---|---:|---|---|---|
| 1 | [Time Series Analysis with StatsModels](https://www.youtube.com/watch?v=foMbacbuAQk) | Allen Downey, PyData Global 2024 (`PyData`) | 89:36 | 0:00–28:35; 50:11–1:00:53; 1:11:47–1:23:00 (~50m at 1×; ~33m at 1.5×) | Trend, seasonality, decomposition, train/test splitting and lag-based forecasting (skip unrelated StatsModels API portions) | Core |
| 2 | [An introduction to conformal prediction](https://www.youtube.com/watch?v=QFtdTyIWrz8) | Inge van den Ende (`PyLadies Amsterdam`) | 99:50 | 9:35–54:31 (~45m at 1×; ~30m at 1.5×) | Clear walkthrough of split conformal calibration and confidence levels; skip the later CQR sections | Core |
| 3 | [Quantiles and Percentiles, Clearly Explained!!!](https://www.youtube.com/watch?v=IFKQLDmRK0Y) | Josh Starmer (`StatQuest with Josh Starmer`) | 6:30 | Full video | Quick refresher on quantiles used to compute conformal interval radii | Supplementary |
| 4 | [StatQuest: Quantile-Quantile Plots (QQ plots), Clearly Explained](https://www.youtube.com/watch?v=okjYjClSjOg) | Josh Starmer (`StatQuest with Josh Starmer`) | 6:55 | Full video | Helps interpret residual normality diagnostics starting in Week 2 | Supplementary |

### Papers

Read only the assigned sections—do not read every appendix or proof unless you are curious.

| Order | Paper | Authors / venue / ID | Direct PDF | Read | What to extract for ConformalTS | Priority |
|---:|---|---|---|---|---|---|
| 1 | A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification | Anastasios N. Angelopoulos and Stephen Bates, *Foundations and Trends in Machine Learning*, 16(4), 2023 (`arXiv:2107.07511`) | [Direct PDF](https://arxiv.org/pdf/2107.07511) | Sections 1–3 | Split-conformal construction for regression, score definition, finite-sample `(n+1)` rank, and why marginal coverage does not guarantee conditional coverage | Core |
| 2 | A Tutorial on Conformal Prediction | Glenn Shafer and Vladimir Vovk, *JMLR*, 9, 2008 | [Direct PDF](https://www.jmlr.org/papers/volume9/shafer08a/shafer08a.pdf) | Sections 1–2 | Meaning of exchangeability and why temporal dependence or shifts weaken standard conformal guarantees | Core |
| 3 | Distribution-Free Predictive Inference for Regression | Jing Lei, Max G'Sell, Alessandro Rinaldo, Ryan J. Tibshirani and Larry Wasserman, *JASA*, 113(523), 2018 (`arXiv:1604.04173`) | [Direct PDF](https://arxiv.org/pdf/1604.04173) | Sections 1–3.1 | Formal regression notation and finite-sample coverage statement for split conformal prediction | Supplementary |

---

## Step-by-step project activities

You do **not** need to build a forecasting library or rewrite `conformal.py` from scratch. The codebase and Colab notebook
already implement the pipeline; your job this week is to run, inspect and understand it:

1. **Set up locally or open Colab:** either run `pip install -r requirements.txt` and `python -m pytest` locally, or open
   `ConformalTS_Colab.ipynb` in Google Colab and run Section 0 (`Setup` + `Library code`).
2. **Run the Week 1 synthetic demonstration:** run the introductory synthetic cell in `ConformalTS_Colab.ipynb` (Section 0b)
   comparing Split Conformal coverage on an **exchangeable** synthetic series against an **autocorrelated + shifted** synthetic
   series. Note how empirical coverage and interval width change.
3. **Load and inspect ETTh1:** run Section 1 of `ConformalTS_Colab.ipynb` (or `conformalts.datasets.load_dataset("etth1")`)
   and verify the dataset-inspection checklist (`OT` oil temperature, hourly frequency, `17,420` rows, zero gaps/missing values).
4. **Inspect chronological split boundaries:** run `rolling_origins` (or check the printed origin bounds in Section 2) and
   confirm `train < val < bias < cal < test` never overlap and the third origin ends at `17,420`.
5. **Read `src/conformalts/conformal.py`:** trace `estimate_bias`, `calibration_stats`, `conformal_rank`, `conformal_radius`
   (including the `+inf` overflow case), and `split_conformal` against Chapter 4 and Chapter 5 above. You may use AI tools to
   ask line-by-line questions about the code, provided you verify the explanation against the source file.
6. **Record observations:** share one observation and one unresolved question in the project chat (and log any synthetic run
   notes if applicable).

---

## Collaboration activities (asynchronous, 10 mentees)

Everything is asynchronous—no meetings, live lectures, video calls or attendance checks. To keep discussion lively across
all 10 mentees without creating permanent topic silos, use **five temporary rotating pairs** for Week 1:

* **Pair 1:** time-series fundamentals, lags and chronological splitting (`Train -> Val -> Bias -> Cal -> Test`).
* **Pair 2:** quantiles, empirical coverage, mean width and Winkler interval score.
* **Pair 3:** Split Conformal steps, nonconformity scores and the `(n + 1)` finite-sample rank (`+inf` edge case).
* **Pair 4:** exchangeability, marginal coverage and why dependent or shifted series violate them.
* **Pair 5:** ETTh1 (`OT`) dataset validation, separate bias-block motivation and leakage risks.

**Every mentee must:**
1. Study the core videos and assigned paper sections.
2. Post a short explanation of their pair's topic (and one limitation/assumption) in their own words in the shared chat.
3. Contribute one observation from the synthetic demo or ETTh1 inspection and one open question.
4. Read and reply constructively to at least one other mentee's post.

---

## Weekly completion checklist

- [ ] Watched Core Videos 1 and 2 and read assigned sections of Angelopoulos & Bates (2023) and Shafer & Vovk (2008).
- [ ] Verified local `pytest` run or ran Sections 0–1 (including the Week 1 synthetic demo) in `ConformalTS_Colab.ipynb`.
- [ ] Confirmed ETTh1 summary (`OT` temperature in °C, hourly, `17,420` rows, zero missing values).
- [ ] Inspected `src/conformalts/conformal.py` and traced `estimate_bias`, `calibration_stats` and `conformal_radius`.
- [ ] Posted your pair summary, one observation/question, and one peer reply in the shared chat.

## Self-assessment

Before moving to [Week 2](../week2/README.md), check that you can answer these without looking at AI output:

1. Why is `ETTh1` (`OT`) *not* an electricity-consumption series, and why do we ignore its six load columns?
2. Suppose `n_cal = 9` and `alpha = 0.10`. What is `k = ceil((n_cal + 1)(1 - alpha))`? What happens if `n_cal = 8` instead?
3. Why must `b = mean(e_bias)` be estimated on an earlier block and frozen before computing `|e_cal,i - b|`?
4. Two methods both get 90% empirical coverage on a test stream, with mean widths `3.2` and `6.8`. Which is more efficient,
   and how does the Winkler interval score penalise misses?
5. Why can shuffling rows in time-series cross-validation produce deceptively narrow intervals?
