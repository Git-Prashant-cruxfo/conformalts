# Contributing to ConformalTS

This is one collaborative four-week research project with two mentors and ten mentees. The core forecasting,
conformal-prediction and evaluation pipeline is already implemented. The primary student contribution is research
understanding, experiment verification, critical interpretation and collaborative reporting.

**WhatsApp is the primary discussion channel. GitHub is the permanent research workspace. Google Colab is used only to
execute experiments.** No Google Docs, Google Drive, Google Sheets or Notion workspace is required. The mentors will
privately share the WhatsApp invitation; the repository does not publish it.

Pull Requests are **not compulsory** for ordinary research participation. Week 1 has no submission and no Git work.
The midterm and final checkpoints are one team submission each, not ten individual projects or reports.

## Three contribution levels

### Level A - Normal research participation

No Git installation, ZIP download, local setup, fork or Pull Request is required.

1. Read the relevant [weekly guide](week1/README.md).
2. Run the assigned Colab sections in your own temporary copy.
3. Understand the methods and verify the outputs.
4. Discuss findings and questions in WhatsApp.
5. If a finding is important enough to preserve, submit a
   [Research Observation issue](.github/ISSUE_TEMPLATE/research_observation.md).
6. Help review team conclusions and report drafts.

Ordinary questions should stay in WhatsApp. GitHub Issues are for durable records, review or action.

### Level B - Research documentation contribution

A mentee may help update the [team research log](docs/team_research_log.md), [results summary](results/results_summary.md)
or [report draft](reports/README.md).

1. Identify the existing file that should change.
2. Discuss the proposed contribution with the team.
3. Fork the repository if necessary.
4. Create a focused branch.
5. Make a small, evidence-based change.
6. Open a Pull Request.
7. Explain the evidence and reasoning behind the change.
8. Request peer review and mentor approval.

If you do not know Git locally, use GitHub's browser-based edit or fork workflow. Do not edit the same report
simultaneously with several people; coordinate through WhatsApp and use a focused Pull Request.

### Level C - Software contribution

Discuss meaningful changes with a mentor before implementation.

1. Open or comment on a GitHub issue.
2. Work in a fork or separate branch.
3. Modify canonical source modules in `src/conformalts/`.
4. Add appropriate tests.
5. Never patch the large embedded notebook library cell.
6. Install dependencies and run:

   ```bash
   pip install -r requirements.txt
   python -m pytest
   ```

7. Never push directly to `master`; never force-push.
8. Preserve the fixed scientific protocol unless a mentor-approved issue documents a change.
9. Obtain one mentee review followed by mentor approval.

For code changes, run `python tools/build_notebook.py` only when a mentor approves a canonical notebook update, and verify
it with `python tools/build_notebook.py --check`. Mentees should not commit personal or executed notebook copies.

## Scientific and repository rules

- Keep ETTh1 target `OT` and Appliances target `Appliances`.
- Preserve one-step-ahead univariate forecasting, 90% nominal coverage and the seasonal-naive/LightGBM comparison.
- Preserve Gaussian, Split Conformal and ACI, three chronological origins and separate model-selection,
  bias-estimation, calibration and test blocks.
- Keep level/scale shifts predeclared, gamma at `0.01` with `0.005` and `0.02` sensitivity checks, and no test-set tuning.
- Report per-origin results alongside mean and standard deviation; do not claim significance from three origins.
- Never invent experimental values, citations or results.
- Never commit raw downloaded datasets, credentials, tokens, keys or private information.
- Do not accumulate personal notebook copies in the repository.
- Only the designated editor or mentors may archive an approved team notebook snapshot.

## Research integrity and AI use

AI tools may explain code, debug errors or polish writing, but they must not invent results, citations or metadata. A
student must be able to explain every proposed change and the scientific reasoning behind it. Use the
[pull request template](.github/pull_request_template.md) and [PR explanation template](docs/pr_explanation_template.md)
to document evidence and validation.

No student is required to submit a Pull Request every week.
