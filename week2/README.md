# Week 2: Forecasting Models, Residual Calibration and Prediction Interval Evaluation

[Previous: Week 1](../week1/README.md) | [Project home](../README.md) | [Next: Week 3](../week3/README.md) | [All weeks index](../RESOURCES.md)

> **Mid-term checkpoint (end of Week 2): one collaborative team submission, not ten individual reports.**
> The team submits exactly two things:
> 1. **One 2-3 page progress report PDF** (structure below).
> 2. **One shared executed Colab notebook snapshot** containing the preliminary ETTh1 experiment and its actual outputs,
>    archived through the approved GitHub workflow. Do not add personal notebook copies to the repository.

**Open the Colab notebook:** [ConformalTS_Colab.ipynb](https://colab.research.google.com/github/gitprashanthub69/conformalts/blob/master/ConformalTS_Colab.ipynb)

## Week 2 at a glance

| | |
|---|---|
| **Research objective** | Understand how shared one-step-ahead seasonal-naive and LightGBM forecasts are produced without future leakage, how Gaussian and Split Conformal intervals are built from a frozen bias and untouched calibration residuals, and how to evaluate them honestly. |
| **What you should understand** | The learning objectives below. |
| **Concepts to study** | The teaching guide (sections 1-4). |
| **Core videos and papers** | [Week 2 resources](#week-2-resources-follow-in-order). |
| **Notebook sections** | Sections 0-4 on ETTh1 with `DATA_KEYS = ["etth1"]` (optionally `VIEW = "week2"`). See [Run the notebook](#run-the-notebook-in-week-2). |
| **What to inspect** | Natural-holdout point forecasts, Gaussian vs Split Conformal coverage, width and interval score, per-origin spread, residual histogram and Q-Q plot. |
| **Team discussion** | Optional, asynchronous, in the WhatsApp group. |
| **Submission status** | **One team progress report PDF + one shared executed notebook, at the end of Week 2.** |

**Time budget:** about 8 hours for core videos, assigned paper sections, the ETTh1 natural-holdout run, diagnostics and
the team's progress report (plus about 1.5 hours optional supplementary material).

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

## Run the notebook in Week 2

Work in your own saved Colab copy, in a fresh runtime.

1. Set `DATA_KEYS = ["etth1"]` in the Section 1 cell. Optionally set `VIEW = "week2"` to display only the
   natural-holdout Gaussian and Split Conformal results.
2. Run Setup, Section 0, Section 1, Section 2 (experiment grid), Section 3 (tables) and Section 4.1-4.3
   (residual histogram, normal Q-Q plot, coverage vs width).
3. **Be aware:** the Section 2 grid computes all five scenarios and all methods (including ACI) in one call; there is
   no scenario filter. `VIEW` only changes what is displayed. ACI and the shift experiments are Week 3 topics and must
   not appear as completed Week 2 results.
4. Read the notebook's per-origin and mean +/- standard deviation tables for the natural holdout.

**What to inspect and interpret:** which point forecaster is better (MAE, RMSE); how Gaussian and Split Conformal
compare in coverage, mean width and Winkler interval score; whether coverage approaches 90%; what the residual
histogram and Q-Q plot say about the Gaussian assumption; why the three rolling origins differ.

**Optional code reading.** `models.py` (`make_lagged_data`, `seasonal_naive_forecast`), `experiments.py`
(`select_n_estimators`, `interval_streams`): confirm every lag is at least 1 and that all interval methods share the
same forecasts, frozen bias, calibration block and test indices.

---

## Mid-term submission (one team deliverable)

The team decides how to divide the writing and checking among the ten mentees; nobody submits individually.

### Deliverable 1: Mid-term progress report (PDF)

#### Mid-term progress report structure

**Length:** 2-3 pages excluding references.

**1. Research objective and progress.** Briefly explain the research question, why prediction intervals matter and
what work was completed during Weeks 1 and 2.

**2. Dataset and experimental protocol.** Describe ETTh1; the `OT` target (transformer oil temperature); hourly
sampling; chronological rolling origins; 90% nominal coverage; the train, model-selection, bias-estimation,
calibration and test blocks; and why chronological separation is necessary.

**3. Methods studied and evaluated so far.** Explain seasonal-naive forecasting; LightGBM with past-only lag
features; Gaussian residual intervals; Split Conformal Prediction; separate frozen bias estimation; and untouched
conformal calibration. Do not present ACI as a completed Week 2 result; it is the main focus of Week 3.

**4. Preliminary results.** Use actual notebook results. Include a compact table:

| Component | Required metrics |
|---|---|
| Seasonal-naive forecasting | MAE, RMSE |
| LightGBM forecasting | MAE, RMSE |
| Gaussian intervals | Coverage, mean width, Winkler interval score |
| Split Conformal intervals | Coverage, mean width, Winkler interval score |

Show results for the three chronological origins and report mean +/- standard deviation. Include or discuss the
calibration residual histogram and normal Q-Q plot.

**5. Interpretation.** Explain which point forecaster performs better in the observed preliminary evaluation; how
Gaussian and Split Conformal compare; whether empirical coverage approaches 90%; what interval width says about
efficiency; what the residual diagnostics imply about Gaussian assumptions; and why different rolling origins may
produce different results. Do not invent conclusions or claim that one method universally wins.

**6. Limitations and next steps.** Mention temporal dependence; the limitation of exchangeability-based coverage
arguments; that there are only three rolling origins; the preliminary nature of the results; and why the results do
not establish universal or conditional coverage. State the planned work: **Week 3:** ACI and controlled level/scale
distribution shifts. **Week 4:** UCI Appliances, cross-dataset comparison, robustness and final reporting. Do not
include unexecuted Week 3 or Week 4 results.

### Deliverable 2: Shared executed Colab notebook

The team must:

1. Open a temporary copy of the [canonical Colab notebook](https://colab.research.google.com/github/gitprashanthub69/conformalts/blob/master/ConformalTS_Colab.ipynb).
2. Set `DATA_KEYS = ["etth1"]`.
3. Run the relevant research sections (0-4) in a fresh runtime.
4. Preserve the actual output tables and plots.
5. Ensure the outputs agree with the report.
6. The designated editor exports the reviewed executed notebook and submits it through the approved GitHub branch and
   Pull Request workflow, or mentors archive the approved snapshot.
7. Ensure the notebook contains no credentials, tokens, raw downloaded datasets or unnecessary sensitive outputs.

Do not add personal notebook copies to the public repository, and do not add fabricated or hand-typed outputs.

---

## Optional discussion with the team

No meetings or attendance. Use the WhatsApp group to compare observations, ask about unexpected numbers and review each
other's report paragraphs. Use GitHub Issues for durable observations or tracked work. Typical topics: the
point-forecast comparison, Gaussian vs Split Conformal, the residual diagnostics, and fact-checking every number in the
report against the notebook.

---

## Team checkpoint checklist

This is a team checklist, not an individual coding assignment.

- [ ] Everyone has watched the Core videos and read the assigned paper sections (individual learning, not submitted).
- [ ] The team ran Sections 0-4 on ETTh1 in a fresh runtime with `DATA_KEYS = ["etth1"]`.
- [ ] Per-origin and mean +/- standard deviation results are in the notebook and agree with the report tables.
- [ ] The residual histogram and Q-Q plot are interpreted in the report.
- [ ] The 2-3 page report contains all six sections; ACI and Week 3-4 results are not presented as completed.
- [ ] Exactly one reviewed team notebook snapshot is archived under `submissions/midterm/` through the approved GitHub
  workflow; the official submission is handled through the WiDS manager's portal.

## Self-assessment

1. Why does LightGBM use `origin["val"]` to pick `n_estimators` and a separate `origin["bias"]` block to compute `b`?
2. On ETTh1, `window = 24`. Why are the first `23` values of `rolling_coverage` equal to `NaN`?
3. If the Q-Q plot curves sharply upward on the right and downward on the left (heavy tails), how can that affect Gaussian
   `90%` intervals compared with Split Conformal?
4. Why is it misleading to inspect only the average coverage across 3 origins without also reporting the per-origin numbers or SD?
