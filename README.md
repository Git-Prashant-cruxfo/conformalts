# ConformalTS: Reliable Time-Series Forecasting under Distribution Shift

A four-week **collaborative** research project for WiDS 6.0 (IIT Bombay Analytics Club): two mentors (a mentor and a
co-mentor), 10 mentees, one research question, one shared forecasting pipeline, one codebase, one common experimental
study and two jointly developed final deliverables. The project is entirely asynchronous (chat, GitHub issues, pull
requests).

**Start here:** [Open the Colab notebook](https://colab.research.google.com/github/gitprashanthub69/conformalts/blob/master/ConformalTS_Colab.ipynb) · [Week 1 guide](week1/README.md)

| When | What is submitted |
|---|---|
| **Week 1** | **Nothing. Learning only.** No report, notes, screenshots, GitHub tasks or notebook. |
| **Week 2 (mid-term)** | **One team submission:** a progress report PDF and one shared executed Colab notebook snapshot archived through the approved GitHub workflow. |
| **Week 3** | No separate formal report. |
| **Week 4 (final)** | **Two final deliverables:** a 6-8 page well-researched report PDF (excluding references) and the final executable `ConformalTS_Colab.ipynb`. |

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
| ETTh1 (primary) | Electricity transformer *temperature* | `OT` (°C) | hourly | 17,420 |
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
  `gamma = 0.01` is primary, `0.005` and `0.02` are pre-declared sensitivity checks.

## Experiments

Per dataset: three chronological rolling origins, each with train / model-selection / bias-estimation / calibration /
test blocks. The configured validation segment is split in half: its first half selects LightGBM `n_estimators`; its
second half estimates the bias used by all three interval methods. The bias is frozen before scores are computed on
the separate calibration block. Five scenarios: natural holdout, level shifts (`+0.5` and `+1.0` training SD), scale
shifts (`x1.5` and `x2.0` deviations from the training mean). Shifts are controlled synthetic stress tests on the test
stream only, from a predeclared change point halfway through it, using training-only statistics. `gamma` and shift sizes
are predeclared and never selected on test data. Per-origin results are always kept alongside means and standard
deviations.

## Final deliverables (exactly two)

1. A **6-8 page well-researched report PDF** (excluding references): abstract and research question, related work, datasets,
   mathematical methodology, experimental protocol, results and visualisations, cross-dataset comparison,
   distribution-shift analysis, limitations and conclusion, references.
2. **`ConformalTS_Colab.ipynb`**: one executable Colab notebook with research mode (reproduces every table and plot in
   the report) and CSV-upload mode (validated one-step forecast with Gaussian, Split Conformal and ACI intervals).

**Mid-term (end of Week 2, one team submission):** a progress report PDF and one shared executed Colab notebook
snapshot with the preliminary ETTh1 results (see [Week 2](week2/README.md#mid-term-submission-one-team-deliverable)).
Week 1 has no submission.

No separate website, Streamlit app, dashboard, presentation or slide deck.

## Four-week self-contained guides

Each weekly page contains its own complete teaching notes, ordered videos, direct PDF readings, activities, checklists
and self-assessment (also indexed in [RESOURCES.md](RESOURCES.md)):

| Week | Self-contained student guide | Focus |
|---|---|---|
| 1 | [Week 1: Foundations of Time-Series Forecasting and Conformal Prediction](week1/README.md) (**no submission**) | Research question, time-series basics, chronological splitting, Split Conformal, `(n+1)` rank, separate bias block, ETTh1 inspection |
| 2 | [Week 2: Forecasting Models, Residual Calibration and Evaluation](week2/README.md) | Seasonal naive, LightGBM past-only lags, Gaussian vs. Split Conformal, metrics, Q-Q diagnostics, ETTh1 holdout. **Mid-term team submission** |
| 3 | [Week 3: Adaptive Conformal Inference and Distribution Shift](week3/README.md) | Sequential ACI, causal updates, level and scale shifts, rolling coverage, width inflation, `recovery_time` & `gamma` sensitivity |
| 4 | [Week 4: Cross-Dataset Evaluation, Robustness and Reporting](week4/README.md) | UCI Appliances benchmark, cross-domain comparison, CSV-upload QA, reproducibility, 6-8 page well-researched report PDF |

## How the Team Collaborates

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [collaboration manual](docs/collaboration.md). The project is
entirely asynchronous: no scheduled meetings, live sessions, video calls, presentations or attendance requirements.

| Platform | Responsibility |
|---|---|
| WhatsApp | Primary communication for questions, paper discussion, troubleshooting, preliminary observations and coordination. Mentors privately share the invitation. |
| GitHub | Permanent workspace for research documentation, verified findings, experiment records, report drafts, Issues, reviewed contributions and archived deliverables. |
| Google Colab | Experiment execution only. Students use temporary copies or sessions; no shared Google document or Drive submission is required. |

Important links:

- [Contribution guide](CONTRIBUTING.md)
- [Collaboration manual](docs/collaboration.md)
- [Team research log](docs/team_research_log.md)
- [Experiment log](docs/experiment_log.md)
- [Results record](results/README.md)
- [Report drafts](reports/README.md)
- [GitHub Issues](https://github.com/gitprashanthub69/conformalts/issues)
- [GitHub Pull Requests](https://github.com/gitprashanthub69/conformalts/pulls)
- [Week 1 guide](week1/README.md)
- [Week 2 guide](week2/README.md)
- [Week 3 guide](week3/README.md)
- [Week 4 guide](week4/README.md)
- [Open in Colab](https://colab.research.google.com/github/gitprashanthub69/conformalts/blob/master/ConformalTS_Colab.ipynb)

Normal participation does not require Git, a local setup, a fork or a Pull Request. Discuss findings in WhatsApp,
run the assigned Colab sections and use a Research Observation issue when a durable record is useful.

## Repository layout

```text
ConformalTS_Colab.ipynb   standalone Colab notebook (generated by tools/build_notebook.py)
src/conformalts/          config, data, datasets, models, conformal, metrics, experiments, csv_mode
tests/                    unit, leakage, reproducibility, notebook and documentation tests
tools/                    build_notebook.py (embeds tested src/ in notebook), check_resource_links.py
docs/                     collaboration, team research log, experiment log, datasets, metrics and starter issues
results/                  primary result table, summary, and reviewed figure archive
reports/                  shared midterm and final report drafts
submissions/              archive instructions for the two official team submissions
week1/ ... week4/         self-contained weekly student guides and assigned resources
RESOURCES.md              central index linking to each week's resources
CONTRIBUTING.md           student fork/branch contribution guide
SECURITY.md               responsible vulnerability disclosure policy
```

## Development setup (mentors and optional for mentees; not needed in Week 1)

```bash
python -m venv .venv && source .venv/bin/activate   # activate for your OS
pip install -r requirements.txt
python -m pytest
python tools/build_notebook.py --check   # verify ConformalTS_Colab.ipynb matches src/ and tools/
```

Only `pip install -r requirements.txt` is needed for local setup and testing. Mentees should **not** commit personal or
executed notebook copies; mentors regenerate the canonical notebook with `python tools/build_notebook.py` before merging
code changes.

## Key references

See [RESOURCES.md](RESOURCES.md) and the weekly guides for direct PDFs and videos. Core papers: Angelopoulos and Bates
(2023); Shafer and Vovk (2008); Gibbs and Candès (2021); Zaffran et al. (2022); Barber, Candès, Ramdas and Tibshirani
(2023); Candanedo et al. (2017) for the Appliances data.
