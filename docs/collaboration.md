# Collaboration

ConformalTS is a **collaborative** project: two mentors (a mentor and a co-mentor) and 10 mentees, one research
question, one pipeline, one codebase, one report and one notebook — not independent sub-projects.

## Asynchronous working model

The whole project is asynchronous. There are **no scheduled meetings, weekly team meetings, live lectures or workshops,
video calls, mandatory presentations or attendance requirements.** Recorded videos linked in the weekly guides
([Week 1](../week1/README.md), [Week 2](../week2/README.md), [Week 3](../week3/README.md), [Week 4](../week4/README.md),
indexed in [RESOURCES.md](../RESOURCES.md)) are self-paced learning material, not live sessions.

The mentors work alongside the mentees through:

* **Chat:** technical discussion, doubt-solving, and discussion of the papers and the mathematics in the shared project chat.
* **GitHub Issues:** questions, tasks, experiment logs and bugs, each with a temporary owner and a "done when" line.
* **Pull requests and code review:** mentee peer review and mentor approval on code, documentation and result updates.
* **Shared logs:** implementation notes and runs in [experiment_log.md](experiment_log.md).
* **Asynchronous feedback** from the mentors on pull requests, issues and report drafts.

Mentees study the resources independently, run and inspect the shared notebook, ask questions in the chat and contribute to
the common repository at their own pace within each week's checkpoint.

## What is submitted, and when

| When | Submission |
|---|---|
| Week 1 | **None.** Learning only; the self-assessment is for personal use and nothing is collected. |
| Week 2 | **One team submission:** a 2-3 page progress report PDF and one shared executed Colab notebook copy (Google Drive link shared with both mentors; not committed to GitHub). See [Week 2](../week2/README.md#mid-term-submission-one-team-deliverable). |
| Week 3 | No separate formal report. |
| Week 4 | **Two final deliverables:** a 6-8 page research report PDF and the final executable `ConformalTS_Colab.ipynb`. |

There are no weekly individual reading notes, pair reports or mandatory pull requests.

## Student contribution model & responsible AI use

The repository and `ConformalTS_Colab.ipynb` already provide the core forecasting, calibration, shift and evaluation
pipeline. This is a collaborative research project, not a software-development internship: mentees are **not**
expected to write modules or invent a new conformal method. Your primary contribution is learning, research
interpretation, verification, critical discussion and collaboration. Each week you:

1. Study the assigned **Core** videos and paper sections.
2. Run the notebook sections assigned for the week (the run guide is at the top of the notebook).
3. Understand the purpose of important functions and inspect their inputs and outputs.
4. Check data alignment and chronological order, and verify that model features use no future information.
5. Interpret the metrics and graphs and identify questionable results or methodological limitations.
6. Report bugs or suggest improvements in the shared chat or a GitHub issue.
7. Help review the shared report (from Week 2 onward).

**Using AI tools:** AI-assisted implementation is allowed, but understanding is mandatory. AI may explain code, debug
environment errors, check plots and metrics, test whether an interpretation is supported by results, polish writing,
or suggest targeted fixes for an actual bug. AI must **not** replace understanding or invent results, citations, video
metadata, paper claims or experiment outputs. You must be able to explain any change you propose, what each stage does,
why chronological order matters, what each interval method assumes, how metrics are computed and what the limitations
are. Do not blindly copy AI-generated code or prose.

## Where the code lives

`src/conformalts/` (canonical source) -> `tools/build_notebook.py` -> `ConformalTS_Colab.ipynb`. The notebook embeds the
modules in one cell so it runs in Colab; do not edit that cell as a normal workflow. A real bug is fixed in the source
module with tests, mentors review the change and regenerate the notebook. The module-by-module guide is at the end of
the notebook ("Understanding and Working with the Provided Code").

## Possible improvements (suggestions, not assignments)

Examples: additional diagnostic plots, clearer plot labels or reporting tables, better CSV validation or error
messages, robustness checks for missing data and unusual frequencies, additional chronological evaluation windows,
alternative lag configurations as separately labelled exploratory experiments, additional forecasting baselines as
future work, and alternative calibration approaches as future research directions.

Rules: discuss a change with a mentor before changing the core research pipeline; do not tune hyperparameters on the
test set; do not replace the predeclared primary results with exploratory ones; do not silently alter nominal coverage,
`gamma`, shift sizes, dataset definitions or model configuration; keep any approved exploratory experiment clearly
separate from primary results; every genuine source-code change needs an explanation and appropriate tests.

## Task ownership

Optional temporary rotating pairs can be used for discussion and report checking, without permanent topic silos (such
as one person who only does ACI). Everyone should understand the complete research question, all three interval
methods and the full experimental protocol.

## Workflow

1. **Issues:** optional tasks, bug reports and questions live as GitHub issues (template in `.github/ISSUE_TEMPLATE`; starter backlog in
   [starter_issues.md](starter_issues.md)). Decisions go in the issue or [experiment_log.md](experiment_log.md).
2. **Branches and pull requests (only for genuine changes):** fork or branch from `master` for a real code, documentation or logged-result change, discussed with a mentor first, using
   [pr_explanation_template.md](pr_explanation_template.md) via `.github/pull_request_template.md`. Never push directly to
   `master`. For any code change, `python -m pytest` must pass.
3. **Code review (peer review):** every pull request is reviewed first by one mentee, then approved by a mentor (the
   mentor or co-mentor). Reviewers verify clarity, mathematical/methodological alignment, no future-information leakage, and
   that all methods share the same forecasts, calibration block and test timestamps.
4. **Experiment log:** add one entry per logged run to [experiment_log.md](experiment_log.md): date, commit hash,
   configuration, what changed and the result. Never edit a past entry; add a correction below it.
5. **Pre-declared choices:** lags, gamma values, shift sizes, split sizes and the recovery-time definition live in
   `src/conformalts/config.py` and [metrics.md](metrics.md). Change them only by pull request with a clear reason, and never
   after inspecting test results.
6. **Honest reporting:** report only numbers produced by logged runs of the notebook, keep per-origin results alongside
   means and standard deviations, and do not claim statistical significance from three rolling origins.
7. **Notebook:** `ConformalTS_Colab.ipynb` is generated by `python tools/build_notebook.py` from `src/` and
   `tools/build_notebook.py`. Mentees must **not** commit `ConformalTS_Colab.ipynb`; only mentors regenerate it before a
   merge (`python tools/build_notebook.py --check` verifies it is current).

## Contribution record (optional)

If you make a genuine contribution (a bug report, a verified check, an accepted improvement, a report section review),
you may add a row. Nothing is required each week.

| Week | Mentee | Contribution (what you did and why it mattered) | Link (PR / issue) | Reviewed by |
|---|---|---|---|---|
| | | | | |
