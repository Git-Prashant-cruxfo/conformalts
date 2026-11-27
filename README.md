# ConformalTS: Trustworthy Forecast Intervals Under Distribution Shift

A 4-week, paper-driven, Python-only research project (moderate to advanced). Zero budget: Google Colab free tier, open datasets, open-source libraries.

A forecast without an uncertainty range is a guess. We build forecast intervals with a **mathematical coverage guarantee** (conformal prediction) and test whether that guarantee survives on real time series where the data drifts.

**Research question:** On real time series, do conformal methods (split conformal, CQR, ACI, EnbPI) keep their promised 90% coverage under distribution shift, and how much interval width do they cost compared to a plain Gaussian interval?

**Why this is a good project:**
- It is probability and statistics first, with ML and DL as the engine, so it reads as real data science and AI/ML work.
- Every claim is a number: empirical coverage, interval width, interval score.
- It is built from papers (10 to 20 pages each), not from a tutorial, so you have to understand it to implement it.
- Easy to explain: *we make forecasts that know how wrong they might be, and prove it.*

**Why no agentic or GenAI core:** the best fit for a probability-research project is ML plus a small DL model. Agents would add noise, not insight. An optional stretch is listed in Week 4.

## Weekly plan

| Week | Folder | Reading and watching |
|---|---|---|
| 1 | [Probability foundations](week1/README.md) | 2-3 papers, 5-6 videos |
| 2 | [Forecasting baselines](week2/README.md) | 2-3 papers, 5-6 videos |
| 3 | [Distribution shift](week3/README.md) | 2-3 papers, 5-6 videos |
| 4 | [Analysis and delivery](week4/README.md) | 2-3 papers, 5-6 videos |

Each week folder has its own README with tasks, papers and videos. All links in one place: [RESOURCES.md](RESOURCES.md).

## Repo structure

```
README.md            project overview (this file)
RESOURCES.md         every paper and video link
requirements.txt     Python dependencies
docs/                metrics, datasets, risks, resume bullets, registration blurb
data/                downloaded datasets (git-ignored)
src/conformalts/     shared code skeleton (you implement it)
tests/               specs for the metrics and conformal methods
week1/ ... week4/    weekly README + notebooks, results, reports
results/             final tables and figures
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest   # tests fail until you implement the functions: that is the point
```

## Submissions

- Mid-term report: end of Week 2
- End-term report and the complete project: end of Week 4
