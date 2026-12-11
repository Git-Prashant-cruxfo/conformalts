# Starter GitHub Issues

An **optional backlog** of 19 verification, interpretation and reporting tasks for Weeks 2 to 4, aligned with [Week 1](../week1/README.md), [Week 2](../week2/README.md),
[Week 3](../week3/README.md) and [Week 4](../week4/README.md). Tasks are **unassigned and optional**: mentees may volunteer by
commenting on an issue, and rotating pairs are encouraged so everyone learns the full pipeline. Nothing here is a
required individual submission, and there are no weekly reading-note tasks.

Code contributions are welcome whenever an actual bug, documentation gap or test improvement is found, but mentees are
**not** required to write forecasting algorithms from scratch or perform deliberate code-breaking exercises. Every pull
request uses [pr_explanation_template.md](pr_explanation_template.md), is reviewed first by one mentee, and is approved by a
mentor (`mentor` or `co-mentor`). Mentees must **not** commit `ConformalTS_Colab.ipynb`; a proposed code change goes in the source module under `src/conformalts/` after discussing it with a mentor.

**Where outputs go:** archive the four verified notebook exports (`per_origin_interval_metrics.csv`,
`point_forecast_metrics.csv`, `validation_model_selection.csv` and `summary_across_origins.csv`) in `results/`,
archive reviewed plots in `results/figures/`, and log every run in [experiment_log.md](experiment_log.md). Research
observations may be submitted through the
[Research Observation issue template](../.github/ISSUE_TEMPLATE/research_observation.md).

## Week 1: learning only

Week 1 has **no GitHub tasks and no submission**. Use the WhatsApp group for questions; see
[Week 1](../week1/README.md).

## Week 2 (`week-2`): Forecasting models, residual calibration and evaluation

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 1 | Verify past-only lag features (`models.py`) and shared alignment (`experiments.py`) | Explanation & validation | none | Written check confirms all ETTh1 lags are `>= 1`, `n_estimators` uses `origin["val"]` only, and Gaussian/Split share identical `yhat` and `b`. | Mentee peer, then mentor |
| 2 | Run ETTh1 natural-holdout baseline across all 3 origins and log results | Notebook run & validation | 1 | Per-origin and summary CSVs saved from the notebook and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then mentor |
| 3 | Compare seasonal naive vs. LightGBM and Gaussian vs. Split Conformal on ETTh1 natural holdout | Interpretation | 2 | Short analysis compares MAE/RMSE, empirical coverage, mean width, Winkler interval score and across-origin variation. | Mentee peer, then co-mentor |
| 4 | Interpret ETTh1 Origin-0 residual histogram and normal Q-Q diagnostic plots | Interpretation | 2 | Observations note skewness/heavy tails in `cal_residuals - b` and explain when Gaussian residual assumptions fail. | Mentee peer, then co-mentor |
| 5 | Check `metrics.py` definitions and `rolling_coverage` warm-up behaviour | Explanation & validation | none | Short note confirms Winkler score penalty direction and why the first `window - 1` entries (`23` on ETTh1) are `NaN`. | Mentee peer, then co-mentor |
| 6 | Midterm team submission: draft and audit the single 2-3 page progress report PDF and prepare the one shared executed Colab notebook | Report | 2, 3, 4 | One report and one reviewed notebook snapshot match each other, contain only actual ETTh1 outputs and present no ACI or Week 3-4 results. | Mentee peer, then mentor & co-mentor |

## Week 3 (`week-3`): Adaptive Conformal Inference and distribution shift

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 7 | Explain `AdaptiveConformalPredictor` causal order (`predict` before `update`) and `alpha_t` bounds | Explanation | none | Short note traces bounded `alpha_t` in `[1/(n+1), n/(n+1)]`, `boundary_rate`, and why `y_t` only enters after step `t` is scored. | Mentee peer, then mentor |
| 8 | Verify synthetic shift definitions (`apply_shift`) use training-only statistics | Explanation & validation | 1 | Written check confirms level (`+0.5`, `+1.0` SD) and scale (`x1.5`, `x2.0`) shifts run on test copies using `train_mean`/`train_std` only. | Mentee peer, then mentor |
| 9 | Run full ETTh1 shift grid (`gamma = 0.01`, 3 origins, 5 scenarios) and log results | Notebook run & validation | 2, 7, 8 | All ETTh1 per-origin and summary tables saved from Colab and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then co-mentor |
| 10 | Interpret predeclared ETTh1 `gamma` sensitivity (`0.005`, `0.01`, `0.02`) | Interpretation | 9 | Summary compares post-shift coverage, mean width and `boundary_rate` across `gamma` without tuning `gamma` on test outcomes. | Mentee peer, then mentor |
| 11 | Interpret ETTh1 rolling coverage, width inflation, excess misses and `recovery_time` caveats | Interpretation | 9 | Note contrasts level vs. scale shift effects on lag-1 LightGBM, explains `24`-step `recovery_time` discreteness, and identifies ACI failure cases. | Mentee peer, then co-mentor |
| 12 | Review Origin-0 rolling-coverage and `alpha_t` plots around the change point | Interpretation | 9 | Annotated interpretation confirms plots match summary tables for `scale` (`x2.0`) and `level` (`+1.0` SD). | Mentee peer, then co-mentor |

## Week 4 (`week-4`): Cross-dataset evaluation, QA and final report

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 13 | Run full UCI Appliances benchmark (3 origins, 5 scenarios, `gamma` sensitivity) (pairs welcome) | Notebook run & validation | 9, 10 | Appliances tables generated in Colab using only `date` and `Appliances` (Wh), saved to `results/` and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then mentor |
| 14 | Cross-dataset interpretation: ETTh1 vs. Appliances & synthetic scale-shift negativity caveat | Interpretation | 13 | Analysis contrasts smooth thermal dynamics with spiky nonnegative `Appliances` Wh and explicitly notes negative synthetic scale-shift values below `mean_train`. | Mentee peer, then mentor |
| 15 | QA CSV-upload mode (`csv_mode.py` & Colab Section 7) on valid and invalid CSVs | QA & verification | 1 | Tested on valid (`>= 200` rows) and malformed CSVs (gaps, `< 200` rows, `missing="ffill"`); exported next-step & replay CSVs checked. | Mentee peer, then co-mentor |
| 16 | Final reproducibility QA: fresh Colab `Runtime > Run all` and local `pytest` / `--check` | QA & verification | 13, 15 | Full Colab run completes cleanly, `python -m pytest` passes, and `python tools/build_notebook.py --check` passes. | Mentee peer, then mentor & co-mentor |
| 17 | Report draft: Abstract, Research Question, Related Work, Datasets & Methodology (pairs welcome) | Report | none | Sections cover domain differences, licences (`CC BY-ND 4.0` / `CC BY 4.0`), frozen bias design, equations and caveats matching `docs/`. | Mentee peer, then mentor |
| 18 | Report draft: Experimental Protocol, Results, Cross-Dataset & Distribution-Shift Analysis (pairs welcome) | Report | 13, 14 | Every table, figure and per-origin mean +/- SD matches `results/` CSVs with no unsupported statistical significance claims. | Mentee peer, then co-mentor |
| 19 | Report draft: Limitations, Conclusion, References & Final Audit (pairs welcome) | Report | 17, 18 | Final PDF is 6-8 pages excluding references, is well-researched, matches the notebook and logged CSVs, and every citation matches `RESOURCES.md` / weekly guides. | Mentee peer, then mentor & co-mentor |
