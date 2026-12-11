# Week 2: Forecasting Models, Residual Calibration and Prediction Interval Evaluation

[Previous: Week 1](../week1/README.md) | [Project home](../README.md) | [Next: Week 3](../week3/README.md) | [All weeks index](../RESOURCES.md)

**Research objective:** Understand how ConformalTS produces shared one-step-ahead LightGBM and seasonal-naive forecasts
without future leakage, constructs Gaussian and Split Conformal intervals from frozen bias and untouched calibration
residuals, evaluates them with point and interval metrics, and checks Gaussian assumptions via residual diagnostics.

**Time budget:** ~8 hours for core videos, assigned paper sections, running the ETTh1 natural-holdout baseline,
diagnostic interpretation and preparing the mid-term progress report (plus ~1.5 hours optional supplementary material).

---

## Learning objectives

By the end of Week 2, every mentee should be able to explain:

1. Why a simple seasonal-naive forecaster is a necessary baseline before trusting LightGBM.
2. How lag-based feature engineering turns a univariate time series into a supervised regression table.
3. Why every lag must be `>= 1` so future information never enters a feature row.
4. How LightGBM (`LGBMRegressor`) is configured in `src/conformalts/config.py` and `src/conformalts/models.py`.
5. Why the configured validation block is split chronologically in half: first half for `n_estimators` selection, second
   half for bias estimation.
6. How Gaussian residual intervals and Split Conformal intervals use the exact same `yhat`, frozen `b`, calibration residuals
   and test timestamps.
7. What MAE, RMSE, empirical coverage, mean width, Winkler interval score and rolling coverage (with warm-up `NaN`s) measure.
8. How to read a residual histogram and normal Q-Q plot to diagnose when Gaussian interval assumptions fail.

---

## Teaching guide

### 1. Seasonal-naive baseline and lag-based feature engineering

Before running a gradient-boosted tree model, we benchmark against **seasonal naive**:

`yhat_t = y_{t - m}`

where `m` is the daily seasonal period (`m = 24` hours for ETTh1; `m = 144` ten-minute steps for Appliances). If a complex
model barely beats seasonal naive on MAE or RMSE, that immediately flags weak predictability or over-parameterisation.

To train **LightGBM** (`src/conformalts/models.py: make_lagged_data`), each row predicting `y_t` only sees past observations:

`x_t = (y_{t - L_1}, y_{t - L_2}, ..., y_{t - L_p})`, with every lag `L_j >= 1`.

For ETTh1, the predeclared lag set in `src/conformalts/config.py` is `(1, 2, 3, 6, 12, 24, 48, 168)`—capturing recent
hours (`1–12`), daily cycles (`24, 48`) and one week (`168`). Because `L_j >= 1`, `forecast_stream` at timestamp `t` produces
the exact same number as calling `predict_next` on the truncated history `values[:t]`.

### 2. Fixed LightGBM settings and two-stage validation split

In `src/conformalts/config.py`, all LightGBM hyperparameters (`learning_rate = 0.05`, `num_leaves = 15`,
`deterministic = True`, `random_state = 42`, `n_jobs = 1`) are predeclared and fixed. Only `n_estimators in {100, 300}` is
selected per origin using validation RMSE on the **first half of the validation block** (`origin["val"]`, 500 rows for ETTh1):

```text
Train (8,000) --> Model selection (500) --> Bias estimation (500) --> Calibration (1,000) --> Test (2,000)
```

Once `n_estimators` is selected and the forecaster is frozen, the **second half (`origin["bias"]`, 500 rows)** estimates the
scalar bias `b = mean(y_bias - yhat_bias)`. Only after `b` is frozen do we evaluate the untouched **calibration block
(`origin["cal"]`, 1,000 rows)** to obtain `e_cal,i = y_i - yhat_i`.

### 3. Gaussian vs. Split Conformal intervals on identical forecasts

Both Week 2 interval methods share the same point forecast `yhat_t`, frozen centre shift `b`, calibration residuals `e_cal`,
and test timestamps (`src/conformalts/experiments.py: interval_streams`):

* **Gaussian residual interval** (`gaussian_interval`): assumes `e_cal - b` is approximately normal with constant variance:

  `[yhat_t + b - z_{1 - alpha/2} * sd,  yhat_t + b + z_{1 - alpha/2} * sd]`

  where `z_{0.95} ≈ 1.645` for `alpha = 0.10` and `sd = std(e_cal - b, ddof=1)`.
* **Split Conformal interval** (`split_conformal`): makes no normality assumption, setting radius `q` to the
  `ceil((n_cal + 1)(1 - alpha))`-th smallest value of `|e_cal,i - b|` (with `n_cal = 1,000` and `alpha = 0.10`, rank
  `ceil(1001 * 0.90) = 901`).

### 4. Metrics and residual diagnostics

In `src/conformalts/metrics.py`:

* **Point accuracy:** `MAE = mean(|y_t - yhat_t|)` and `RMSE = sqrt(mean((y_t - yhat_t)^2))`.
* **Interval metrics:** empirical coverage, mean width, and Winkler interval score (lower is better; combines width with
  `(2 / alpha)` miss penalties).
* **Rolling coverage:** trailing coverage over one day (`window = 24` on ETTh1). The first `window - 1` steps are `NaN`
  (explicit warm-up rather than zero-padding) so partial windows never distort early coverage.
* **Gaussian diagnostics:** a **residual histogram** overlaid with the fitted normal curve and a **normal Q-Q plot**
  (`ConformalTS_Colab.ipynb`, Section 4). Heavy tails (points curving away from the diagonal line at the ends) or strong
  skewness show why Gaussian quantiles can mis-cover even before any distribution shift occurs.

---

## Week 2 resources (follow in order)

### Videos

| Order | Video (direct link) | Speaker / channel | Full runtime | Watch | Why it is included | Priority |
|---:|---|---|---:|---|---|---|
| 1 | [Feature Engineering for Time Series Forecasting](https://www.youtube.com/watch?v=9QtL7m3YS9I) | Kishan Manani, PyData London 2022 (`PyData`) | 42:44 | 4:12–20:56; 26:20–34:41 (~25m at 1×; ~17m at 1.5×) | Converting a time series to lag/window features and preventing future leakage | Core |
| 2 | [Unlocking the Power of Gradient-Boosted Trees (using LightGBM)](https://www.youtube.com/watch?v=qGsHlvE8KZM) | Pedro Tabacof, PyData London 2022 (`PyData`) | 37:17 | Full video (~25m at 1.5×) | How LightGBM builds trees and why tree count (`n_estimators`) and leaf depth matter | Core |
| 3 | [Quantifying Uncertainty in Time Series Forecasting](https://www.youtube.com/watch?v=Bj1U-Rrxk48) | Max Mergenthaler and Fede Garza (`PyData`) | 37:25 | Full video (~25m at 1.5×) | Practical perspective on time-series prediction intervals; compare its claims critically against exchangeability limits | Core |
| 4 | [Backtesting and error metrics for modern time series forecasting](https://www.youtube.com/watch?v=dSTXd8Hx728) | Kishan Manani, PyData London 2024 (`PyData`) | 32:39 | 4:18–18:22; 20:33–24:08 (~18m at 1×; ~12m at 1.5×) | Chronological backtesting across origins and choosing point-forecast metrics | Core |
| 5 | [Understanding, Generating, and Evaluating Prediction Intervals](https://www.youtube.com/watch?v=QT3SsD1kTj8) | Bryan Shalloway (`Posit PBC`) | 18:31 | 7:50–14:49 (~7m) | Concise visual overview of interval evaluation; note that CQR is outside ConformalTS scope | Supplementary |

### Papers

| Order | Paper | Authors / venue / ID | Direct PDF | Read | What to extract for ConformalTS | Priority |
|---:|---|---|---|---|---|---|
| 1 | Another Look at Measures of Forecast Accuracy | Rob J. Hyndman and Anne B. Koehler, *International Journal of Forecasting*, 22(4), 2006 | [Direct PDF](https://robjhyndman.com/papers/mase.pdf) | Sections 1–3 | Strengths/weaknesses of MAE and RMSE and why naive baselines ground model evaluation | Core |
| 2 | LightGBM: A Highly Efficient Gradient Boosting Decision Tree | Guolin Ke et al., *NeurIPS*, 2017 | [Direct PDF](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) | Sections 1–2 | Background for the shared point forecaster in `models.py` | Core |
| 3 | Strictly Proper Scoring Rules, Prediction, and Estimation | Tilmann Gneiting and Adrian E. Raftery, *JASA*, 102(477), 2007 | [Direct PDF](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) | Section 1 and Section 6.2 (interval score) | Theoretical basis for evaluating interval forecasts via the Winkler interval score rather than coverage alone | Supplementary |
| 4 | Conformal Prediction Under Covariate Shift | Ryan J. Tibshirani, Rina Foygel Barber, Emmanuel J. Candès and Aaditya Ramdas, *NeurIPS*, 2019 (`arXiv:1904.06019`) | [Direct PDF](https://arxiv.org/pdf/1904.06019) | Sections 1–2 | Conceptual motivation for why distribution shifts change calibration coverage; reweighting is related work, not implemented here | Supplementary |

---

## Step-by-step project activities

You do **not** need to re-implement LightGBM or the interval functions from scratch. Use the shared codebase and notebook to
verify and interpret the pipeline:

1. **Inspect `models.py` and `experiments.py`:** trace `make_lagged_data`, `seasonal_naive_forecast`, `select_n_estimators`, and
   `interval_streams`. Confirm that every feature uses `lag >= 1` and all interval methods share the same `yhat`, frozen `b`,
   calibration block and test indices.
2. **Run ETTh1 in Colab (`ConformalTS_Colab.ipynb`):** set `DATA_KEYS = ["etth1"]` in Section 1 if you want a fast preliminary
   run, execute Sections 1–4, and inspect the natural-holdout rows (`scenario = "natural"`) across all three rolling origins.
3. **Compare point forecasters:** record seasonal-naive vs. LightGBM MAE and RMSE across the 3 origins.
4. **Compare Gaussian vs. Split Conformal:** compare empirical coverage, mean width, interval score, and per-origin variation.
5. **Diagnose Gaussian assumptions:** inspect the Origin-0 residual histogram and normal Q-Q plot from Section 4 and note
   any skewness or heavy tails.
6. **Log preliminary results:** save outputs from the notebook run and record the run metadata in
   [docs/experiment_log.md](../docs/experiment_log.md).
7. **Mid-term submission (end of Week 2):** collaboratively draft the **2–3 page progress report PDF** (research question,
   ETTh1 data, Gaussian & Split Conformal methodology, preliminary natural-holdout results with spread and limitations, and
   Week 3–4 plan) alongside the working Colab notebook run on ETTh1.

---

## Collaboration activities (asynchronous, 10 mentees)

Rotate pairs from Week 1 so everyone reviews a new area:

* **Pair A:** seasonal naive vs. LightGBM point-forecast comparisons and lag-leakage verification.
* **Pair B:** half-split validation (`val` vs. `bias`) and frozen-bias alignment across methods.
* **Pair C:** Gaussian vs. Split Conformal empirical coverage, width and Winkler interval score trade-offs.
* **Pair D:** residual histogram and Q-Q plot interpretation (when Gaussian intervals under- or over-cover).
* **Pair E:** assembling and fact-checking the 2–3 page mid-term progress report PDF (two primary editors, reviewed by all).

**Every mentee must:** share one analytical observation from the ETTh1 natural-holdout numbers (including across-origin spread),
note one limitation of Gaussian or Split Conformal on real hourly data, and review one peer's note or draft.

---

## Weekly completion checklist

- [ ] Watched Core Videos 1–4 and read assigned sections of Hyndman & Koehler (2006) and Ke et al. (2017).
- [ ] Ran the ETTh1 natural-holdout experiment across all 3 origins in `ConformalTS_Colab.ipynb`.
- [ ] Compared seasonal naive vs. LightGBM (MAE/RMSE) and Gaussian vs. Split Conformal (coverage, width, interval score).
- [ ] Inspected and interpreted the Origin-0 residual histogram and normal Q-Q plot.
- [ ] Logged preliminary run in [docs/experiment_log.md](../docs/experiment_log.md) and contributed to the mid-term 2–3 page
      progress report PDF + working Colab notebook.

## Self-assessment

1. Why does LightGBM use `origin["val"]` to pick `n_estimators` and a separate `origin["bias"]` block to compute `b`?
2. On ETTh1, `window = 24`. Why are the first `23` values of `rolling_coverage` equal to `NaN`?
3. If the Q-Q plot curves sharply upward on the right and downward on the left (heavy tails), how can that affect Gaussian
   `90%` intervals compared with Split Conformal?
4. Why is it misleading to inspect only the average coverage across 3 origins without also reporting the per-origin numbers or SD?
