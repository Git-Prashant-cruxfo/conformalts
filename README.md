# ConformalTS

**Reliable Time-Series Forecasting under Distribution Shift using Conformal Prediction**

A four-week individual research project in statistical machine learning, probability, and time series. The project compares three ways to form one-step-ahead prediction intervals:

1. **Gaussian residual interval** — conventional calibrated residual mean and standard deviation.
2. **Split conformal prediction** — a fixed interval calibrated on a held-out chronological segment.
3. **Adaptive conformal inference (ACI)** — updates its miscoverage level online after each observed outcome.

**Research question:** How do fixed conformal prediction intervals and adaptive conformal inference compare with conventional Gaussian intervals in coverage and interval width when time-series data experiences distribution shift?

The study tests whether ACI improves long-run empirical coverage over fixed split conformal under temporal shift, and quantifies the interval-width cost against a Gaussian residual baseline. It does not assume that any method always wins. Split conformal's finite-sample guarantee relies on exchangeability, which ordinary time series may violate. ACI targets long-run coverage frequency under its stated online protocol; it does not guarantee coverage at every individual prediction.

## What the notebook does

The standalone Google Colab notebook has two modes:

- **Research mode:** evaluates the methods on ETTh1 (Electricity Transformer Temperature, hourly data), with ETTh2 available as an optional replication; reports coverage, mean width, and interval score; and runs a controlled level-shift experiment.
- **Prediction mode:** accepts a CSV with one timestamp column and one numeric target column, validates regular sampling, trains a lag-feature LightGBM forecaster, and returns a next-observation forecast with Gaussian, split-conformal, and ACI intervals.

The upload workflow sorts timestamps, checks the cadence, interpolates interior missing observations only, and requires a sampling frequency when it cannot be inferred. It forecasts one step ahead: ACI needs the actual outcome before updating its next interval, so repeated future intervals without feedback are not promised to cover an entire future trajectory.

## Final submissions

Exactly two hand-in artifacts:

1. `research_report.pdf` — a 6–8 page report with the research question, methods, experimental design, measured results, shift analysis, limitations, and references. The notebook generates the report from the actual experiment outputs; do not fill in results before running the experiments.
2. `ConformalTS_Colab.ipynb` — the complete, executable Colab notebook, including research and CSV-upload modes.

No website, dashboard, slides, or separate application is part of the project. `src/conformalts/` contains reusable development modules and `tests/` verifies their mathematics and chronology; these support the notebook rather than constitute extra submissions.

## Four-week plan

| Week | Focus |
|---|---|
| 1 | Probability foundations, time-series validation, lag baseline, split conformal |
| 2 | Gaussian residual intervals, calibration, chronological backtesting, metrics |
| 3 | ACI and controlled level-shift experiment |
| 4 | Reproducibility, CSV upload workflow, measured report and final review |

Reading and video references are collected in [RESOURCES.md](RESOURCES.md); dataset details are in [docs/datasets.md](docs/datasets.md).

## Development setup

```bash
python -m venv .venv
# Activate .venv for your operating system
pip install -r requirements.txt
python -m pytest
```

The Colab notebook installs its own dependencies and does not require this repository to be cloned.
