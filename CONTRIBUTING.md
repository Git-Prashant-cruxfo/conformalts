# Contributing to ConformalTS

Welcome! ConformalTS is a collaborative four-week research project. The forecasting, conformal and evaluation code is
already implemented so you can focus on learning the methodology, running experiments, checking results and co-authoring
the research report. **Week 1 has no submission and no Git work**; the mid-term (Week 2) is one team submission (report
PDF + shared executed notebook), not individual pull requests. Pull requests are only for genuine, mentor-discussed
changes.

## Before You Start

1. Read the relevant weekly guide first:
   - [Week 1](week1/README.md) · [Week 2](week2/README.md) · [Week 3](week3/README.md) · [Week 4](week4/README.md)
2. Review [docs/collaboration.md](docs/collaboration.md) and [docs/metrics.md](docs/metrics.md) so you understand the
   asynchronous workflow, the separate bias block and the predeclared configuration rules.

## How to Contribute

1. **Discuss first for any change to the core pipeline:** open or comment on a GitHub issue (see [docs/starter_issues.md](docs/starter_issues.md)
   or `.github/ISSUE_TEMPLATE/task.md`) before proposing a meaningful code change.
2. **Work on a fork or separate branch:** never push directly to `master` and never force-push.
3. **Put code fixes in the source modules:** the canonical place is `src/conformalts/` (with tests); never patch the
   large embedded cell in the notebook. See the code guide at the end of `ConformalTS_Colab.ipynb`.
   Exploratory experiments stay clearly separate from primary results and never tune on the test set.
4. **Keep experiments aligned:** do not change statistical formulas, lags, `gamma` values, split sizes or shift magnitudes
   without an approved issue and a documented entry in [docs/experiment_log.md](docs/experiment_log.md).
5. **Do not commit restricted files:**
   - Never commit raw downloaded datasets (`data/*.csv` is git-ignored).
   - Never commit executed notebooks (share them through Google Drive), `.env` files, tokens, keys or local credentials.
   - Mentees must **not** commit `ConformalTS_Colab.ipynb`; only mentors regenerate it (`python tools/build_notebook.py`)
     before a merge unless a mentor explicitly asks otherwise.
6. **Explain and validate your changes:**
   - Fill in `.github/pull_request_template.md` in your own words.
   - If you change Python code or documentation links, run locally:
     ```bash
     pip install -r requirements.txt
     python -m pytest
     ```
   - Tests are mandatory for actual code changes.
7. **Use AI responsibly:** AI tools may help explain code, debug errors or polish writing, but never invent results,
   citations or metadata, and never submit changes you cannot explain yourself.
8. **Peer review:** every pull request is reviewed first by one mentee and then approved by a mentor.
