# Contributing to ConformalTS

Welcome! ConformalTS is a collaborative four-week research project. The forecasting, conformal and evaluation code is
already implemented so you can focus on learning the methodology, running experiments, checking results and co-authoring
the research report.

## Before You Start

1. Read the relevant weekly guide first:
   - [Week 1](week1/README.md) · [Week 2](week2/README.md) · [Week 3](week3/README.md) · [Week 4](week4/README.md)
2. Review [docs/collaboration.md](docs/collaboration.md) and [docs/metrics.md](docs/metrics.md) so you understand the
   asynchronous workflow, the separate bias block and the predeclared configuration rules.

## How to Contribute

1. **Discuss first for code changes:** open or comment on a GitHub issue (see [docs/starter_issues.md](docs/starter_issues.md)
   or `.github/ISSUE_TEMPLATE/task.md`) before proposing a meaningful code change.
2. **Work on a fork or separate branch:** never push directly to `master` and never force-push.
3. **Keep experiments aligned:** do not change statistical formulas, lags, `gamma` values, split sizes or shift magnitudes
   without an approved issue and a documented entry in [docs/experiment_log.md](docs/experiment_log.md).
4. **Do not commit restricted files:**
   - Never commit raw downloaded datasets (`data/*.csv` is git-ignored).
   - Never commit `.env` files, tokens, keys or local credentials.
   - Mentees must **not** commit `ConformalTS_Colab.ipynb`; only mentors regenerate it (`python tools/build_notebook.py`)
     before a merge unless a mentor explicitly asks otherwise.
5. **Explain and validate your changes:**
   - Fill in `.github/pull_request_template.md` in your own words.
   - If you change Python code or documentation links, run locally:
     ```bash
     pip install -r requirements.txt
     python -m pytest
     ```
   - Tests are mandatory for actual code changes.
6. **Use AI responsibly:** AI tools may help explain code, debug errors or polish writing, but never invent results,
   citations or metadata, and never submit changes you cannot explain yourself.
7. **Peer review:** every pull request is reviewed first by one mentee and then approved by a mentor.
