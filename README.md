# ConformalTS: Reliable Time-Series Forecasting under Distribution Shift

ConformalTS is a four-week research project for two mentors and ten mentees. The project has two phases:

1. **Weeks 1-2: individual work.** Every mentee learns independently, runs the ETTh1 baseline, and submits an
   individual midterm report and executed notebook through the official WiDS process.
2. **Weeks 3-4: collaborative work.** After mentors verify one reference ETTh1 baseline, the team jointly studies ACI,
   distribution shifts, the Appliances benchmark, and the final report.

The project remains asynchronous. WhatsApp is for questions and mentor support; GitHub is the permanent learning,
code and research-record repository; Google Colab executes experiments.

**Start here:** [Open the Colab notebook](https://colab.research.google.com/github/Git-Prashant-cruxfo/conformalts/blob/master/ConformalTS_Colab.ipynb) · [Week 1 guide](week1/README.md)

| When | Work | Deliverables |
|---|---|---|
| **Week 1** | Individual learning and preparation | None |
| **Week 2 (midterm)** | Individual ETTh1 baseline experiments | **Two individual files:** one report PDF and one executed Colab notebook snapshot |
| **Week 3** | Collaborative ACI and distribution-shift research | None; results feed the shared research records |
| **Week 4 (final)** | Collaborative Appliances, cross-dataset analysis and reporting | **One team package:** one final report PDF and one canonical executable notebook |

Individual midterm files remain with each mentee and are submitted through the official WiDS process. They are not
uploaded as ten personal files to the public repository.

## Research question

> How do Gaussian residual intervals, Split Conformal Prediction and Adaptive Conformal Inference (ACI) compare in
> coverage, interval efficiency and adaptation behaviour when time-series data experiences temporal dependence and
> distribution shifts?

The project compares the three interval methods under the existing fixed protocol. It does not claim a new conformal
algorithm.

## Fixed scientific scope

One-step-ahead univariate forecasting, 90% nominal coverage, seasonal-naive and LightGBM forecasters, Gaussian,
Split Conformal and ACI intervals, three chronological rolling origins, separate model-selection, bias-estimation,
calibration and test blocks, frozen bias correction, predeclared shifts and gamma sensitivity checks. The ETTh1 target
is `OT`; the Appliances target is `Appliances`.

Do not change the existing formulas, hyperparameters, splits, lags, shift magnitudes or gamma values merely to fit the
two-phase workflow.

## How the team works

| Phase | Participation | GitHub use |
|---|---|---|
| Weeks 1-2 | Individual learning and baseline experiments | Read-only reference; no required Issues, forks or Pull Requests |
| After the midterm | Mentors verify the reference baseline, then the team collaborates | Shared research records, Issues and reviewed changes |
| Weeks 3-4 | Shared ACI, shift, Appliances and final-report work | Team tasks, verified results and Pull Requests for real changes |

WhatsApp is the primary support channel in Weeks 1-2. Collaboration begins only after mentors verify the reference
baseline. GitHub remains public and mentor-controlled; do not add all ten mentees as collaborators.

## Important links

- [Contribution guide](CONTRIBUTING.md)
- [Collaboration manual](docs/collaboration.md)
- [Team research log](docs/team_research_log.md)
- [Experiment log](docs/experiment_log.md)
- [Results record](results/README.md)
- [Report templates](reports/README.md)
- [GitHub Issues](https://github.com/Git-Prashant-cruxfo/conformalts/issues)
- [GitHub Pull Requests](https://github.com/Git-Prashant-cruxfo/conformalts/pulls)
- [Week 1 guide](week1/README.md)
- [Week 2 guide](week2/README.md)
- [Week 3 guide](week3/README.md)
- [Week 4 guide](week4/README.md)
- [Open in Colab](https://colab.research.google.com/github/Git-Prashant-cruxfo/conformalts/blob/master/ConformalTS_Colab.ipynb)

## Repository layout

```text
ConformalTS_Colab.ipynb   canonical notebook generated from src/ and tools/build_notebook.py
src/conformalts/          forecasting, conformal, experiment and CSV-mode implementation
tests/                    unit, notebook and documentation checks
tools/                    notebook builder and link checks
docs/                     collaboration, research records, datasets and metrics
results/                  verified shared results after the baseline handoff
reports/                  individual midterm template and shared final report draft
submissions/              official submission guidance and final-team archive instructions
week1/ ... week4/         weekly guides
```

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python tools/build_notebook.py --check
```
