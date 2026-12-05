# ConformalTS: Reliable Time-Series Forecasting under Distribution Shift

A four-week **collaborative** research project for WiDS 6.0 (IIT Bombay Analytics Club): two mentors (a mentor and a
co-mentor), 10 mentees, one research question, one shared forecasting pipeline, one codebase, one common experimental
study and two jointly developed final deliverables. The project is entirely asynchronous (chat, GitHub issues, pull
requests).

## Research question

> How do Gaussian residual intervals, Split Conformal Prediction and Adaptive Conformal Inference (ACI) compare in
> coverage, interval efficiency and adaptation behaviour when time-series data experiences temporal dependence and
> distribution shifts?

Sub-questions:

1. How do the three interval methods compare under ordinary chronological forecasting conditions?
2. How do they respond to abrupt level and scale shifts (post-shift coverage, adaptation time, interval width)?
3. Are the differences consistent across transformer-temperature and household-energy series?

**Contribution.** A carefully designed, reproducible, cross-domain empirical comparison and a systematic analysis of
coverage-versus-width and adaptation trade-offs. The project does **not** claim a new conformal algorithm.

## Fixed scope

One-step-ahead univariate forecasting, 90% nominal coverage, a seasonal-naive baseline, LightGBM as the primary
forecaster (past-only lags), and three interval methods (Gaussian, Split Conformal, ACI) evaluated with chronological
validation and online one-step evaluation. LSTMs, CQR, EnbPI, RL, LLMs, agents, websites, dashboards and paid APIs are
out of scope.

## Datasets (details in [docs/datasets.md](docs/datasets.md))

| Dataset | Domain | Target | Frequency | Rows |
|---|---|---|---|---|
| ETTh1 (primary) | Electricity transformer *temperature* | `OT` | hourly | 17,420 |
| UCI Appliances Energy | Household appliance energy use | `Appliances` (Wh) | 10 minutes | 19,735 |

Raw files are downloaded at run time and never committed.

## Method in brief (details in [docs/metrics.md](docs/metrics.md))

All three methods use the same LightGBM forecasts, the same untouched chronological calibration block and the same
test timestamps. Bias is estimated as `b = mean(e_bias)` from a separate, earlier bias-estimation block, then
frozen. Calibration residuals are `e_cal,i = y_i - yhat_i`; scores are `|e_cal,i - b|` and the interval centre is
`yhat + b`. The calibration data does not estimate its own centring value:

* **Gaussian:** radius `z_{0.95} * sd(e_i - b)`; assumes roughly normal, stable residuals.
* **Split Conformal:** radius is the `ceil((n+1)(1-alpha))`-th smallest score, and `+inf` if that rank exceeds `n`.
  Its finite-sample guarantee needs exchangeability, which time series and shifts can break.
* **ACI:** fixed calibration scores, `alpha_{t+1} = alpha_t + gamma (alpha - miss_t)`, projected onto
  `[1/(n+1), n/(n+1)]` (a bounded practical implementation). Intervals are built before the target is seen;
  gamma = 0.01 is primary, 0.005 and 0.02 are pre-declared sensitivity checks.

## Experiments

Per dataset: three chronological rolling origins, each with train / model-selection / bias-estimation / calibration /
test blocks. The configured validation segment is split in half: its first half selects LightGBM `n_estimators`; its
second half estimates the bias used by all three interval methods. The bias is frozen before scores are computed on
the separate calibration block. Five scenarios: natural holdout, level shifts (+0.5 and +1.0 training SD), scale shifts
(x1.5 and x2.0 about the training mean). Shifts affect the test stream only, from a predeclared change point halfway
through it, using training-only statistics. Gamma and shift sizes are predeclared and never selected on test data.
Per-origin results are always kept alongside means and standard deviations.

## Final deliverables (exactly two)

1. A **6-8 page research report PDF** (excluding references): abstract and research question, related work, datasets,
   mathematical methodology, experimental protocol, results and visualisations, cross-dataset comparison,
   distribution-shift analysis, limitations and conclusion, references.
2. **`ConformalTS_Colab.ipynb`**: one executable Colab notebook with research mode (reproduces every table and plot in
   the report) and CSV-upload mode (validated one-step forecast with Gaussian, Split Conformal and ACI intervals).

**Mid-term (end of Week 2):** a 2-3 page progress report PDF and a working Colab notebook with preliminary results.

No separate website, Streamlit app, dashboard, presentation or slide deck.

## Four-week roadmap

| Week | Focus |
|---|---|
| [1](week1/README.md) | Research foundations and data: probability, conformal prediction, time-series validation, chronological splitting, first Split Conformal implementation |
| [2](week2/README.md) | Forecasting and calibration: seasonal naive, LightGBM, Gaussian and Split Conformal intervals, metrics, preliminary results. **Mid-term submission** |
| [3](week3/README.md) | ACI and distribution shifts: sequential ACI, level and scale shifts, rolling coverage, adaptation and width trade-offs |
| [4](week4/README.md) | Cross-domain evaluation and research output: Appliances benchmark, robustness checks, visualisations, report, CSV upload workflow, reproducibility |

## How the team works

See [docs/collaboration.md](docs/collaboration.md). The project is entirely asynchronous: there are no scheduled
meetings, live sessions, video calls, presentations or attendance requirements. The two mentors (a mentor and a
co-mentor) guide the research, clarify the mathematics, review code and answer questions through the shared chat,
GitHub Issues, pull requests and shared logs; the 10 mentees study the resources independently, attempt the tasks and
contribute to the common repository.
Task ownership is temporary and everyone understands the whole project.

## Repository layout

```
ConformalTS_Colab.ipynb   standalone Colab notebook (generated by tools/build_notebook.py)
src/conformalts/          config, data, datasets, models, conformal, metrics, experiments, csv_mode
tests/                    unit, leakage, reproducibility, notebook and documentation tests
tools/                    build_notebook.py (embeds the tested code in the notebook), check_resource_links.py
docs/                     datasets, metrics, collaboration, risks and fallbacks, experiment log
week1/ ... week4/         concise weekly plans, each linking to its papers and videos
RESOURCES.md              papers and direct video links, organised by week
```

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate   # activate for your OS
pip install -r requirements.txt
python -m pytest
python tools/build_notebook.py   # regenerate the notebook after changing src/
python tools/build_notebook.py --check   # fail if the notebook no longer matches src/
```

The notebook installs its own dependencies and does not need this repository.

## Key references

See [RESOURCES.md](RESOURCES.md) for papers and videos by week. Core papers: Angelopoulos and Bates (2021); Shafer and Vovk (2008); Gibbs and Candes
(2021); Gibbs and Candes (JMLR 2024, related work on step-size adaptation, not implemented); Barber, Candes, Ramdas and
Tibshirani (2022); Candanedo et al. (2017) for the Appliances data.
