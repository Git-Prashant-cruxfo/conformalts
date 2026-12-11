# Starter GitHub Issues

28 starter tasks across the four weeks, aligned with [Week 1](../week1/README.md), [Week 2](../week2/README.md),
[Week 3](../week3/README.md) and [Week 4](../week4/README.md). Tasks are **unassigned**—mentees volunteer temporarily by
commenting on an issue, and rotating pairs are encouraged so everyone learns the full pipeline.

Code contributions are welcome whenever an actual bug, documentation gap or test improvement is found, but mentees are
**not** required to write forecasting algorithms from scratch or perform deliberate code-breaking exercises. Every pull
request uses [pr_explanation_template.md](pr_explanation_template.md), is reviewed first by one mentee, and is approved by a
mentor (`mentor` or `co-mentor`). Mentees must **not** commit `ConformalTS_Colab.ipynb`.

**Where outputs go:** commit benchmark CSVs to `results/`, saved plots (if archived) to `docs/figures/`, and log every run
in [experiment_log.md](experiment_log.md).

## Week 1 (`week-1`): Foundations of time-series forecasting and conformal prediction

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 1 | Verify local setup (`pip install -r requirements.txt`, `pytest`) and open Colab notebook | QA & verification | none | `python -m pytest` passes locally or `ConformalTS_Colab.ipynb` runs Section 0 cleanly in Colab. | Mentee peer, then co-mentor |
| 2 | Write Week 1 reading notes on exchangeability, `(n+1)` rank and marginal coverage | Reading & notes | none | Short own-words notes on Angelopoulos & Bates (2023) and Shafer & Vovk (2008) cover assumptions and one limitation each. | Mentee peer, then mentor |
| 3 | Run and interpret the Week 1 synthetic demo (exchangeable vs. autocorrelated/shifted) | Notebook run & validation | 1, 2 | Notebook Section 0b output recorded and a short explanation states why empirical coverage changes when exchangeability breaks. | Mentee peer, then co-mentor |
| 4 | Inspect `load_dataset("etth1")` output and verify `OT` temperature metadata | Notebook run & validation | 1 | Confirmed ETTh1 output matches [datasets.md](datasets.md) (`17,420` hourly rows, `OT` in °C, zero missing/duplicate timestamps). | Mentee peer, then co-mentor |
| 5 | Trace chronological splitting (`Train -> Val -> Bias -> Cal -> Test`) and `rolling_origins()` | Explanation | 1 | Own-words summary explains why random splits leak and confirms the 3 ETTh1 origin boundaries are non-overlapping and reach `17,420`. | Mentee peer, then mentor |
| 6 | Trace `conformal.py`: frozen bias block, `|e_cal - b|` scores and `+inf` rank overflow | Explanation | 2 | Short walkthrough explains why `b` comes from `origin["bias"]`, why calibration does not re-estimate `b`, and when radius is `+inf`. | Mentee peer, then mentor |

## Week 2 (`week-2`): Forecasting models, residual calibration and evaluation

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 7 | Write Week 2 reading notes on forecast baselines, LightGBM and proper interval scoring | Reading & notes | none | Structured notes on Hyndman & Koehler (2006), Ke et al. (2017) and Gneiting & Raftery (2007) include one ConformalTS limitation each. | Mentee peer, then co-mentor |
| 8 | Verify past-only lag features (`models.py`) and shared alignment (`experiments.py`) | Explanation & validation | 5, 6 | Written check confirms all ETTh1 lags are `>= 1`, `n_estimators` uses `origin["val"]` only, and Gaussian/Split share identical `yhat` and `b`. | Mentee peer, then mentor |
| 9 | Run ETTh1 natural-holdout baseline across all 3 origins and log results | Notebook run & validation | 4, 8 | Per-origin and summary CSVs saved from the notebook and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then mentor |
| 10 | Compare seasonal naive vs. LightGBM and Gaussian vs. Split Conformal on ETTh1 natural holdout | Interpretation | 9 | Short analysis compares MAE/RMSE, empirical coverage, mean width, Winkler interval score and across-origin variation. | Mentee peer, then co-mentor |
| 11 | Interpret ETTh1 Origin-0 residual histogram and normal Q-Q diagnostic plots | Interpretation | 9 | Observations note skewness/heavy tails in `cal_residuals - b` and explain when Gaussian residual assumptions fail. | Mentee peer, then co-mentor |
| 12 | Check `metrics.py` definitions and `rolling_coverage` warm-up behaviour | Explanation & validation | 7 | Short note confirms Winkler score penalty direction and why the first `window - 1` entries (`23` on ETTh1) are `NaN`. | Mentee peer, then co-mentor |
| 13 | Mid-term submission: draft and audit 2-3 page progress report PDF + Colab notebook (pairs welcome) | Report | 9, 10, 11 | Preliminary ETTh1 PDF and working Colab run reviewed by peers and approved by mentors without unsupported claims. | Mentee peer, then mentor & co-mentor |

## Week 3 (`week-3`): Adaptive Conformal Inference and distribution shift

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 14 | Write Week 3 reading notes on ACI and conformal inference beyond exchangeability | Reading & notes | none | Notes on Gibbs & Candes (2021), Zaffran et al. (2022) and Barber et al. (2023) explain `alpha_t` adaptation and non-exchangeability limits. | Mentee peer, then mentor |
| 15 | Explain `AdaptiveConformalPredictor` causal order (`predict` before `update`) and `alpha_t` bounds | Explanation | 6, 14 | Short note traces bounded `alpha_t` in `[1/(n+1), n/(n+1)]`, `boundary_rate`, and why `y_t` only enters after step `t` is scored. | Mentee peer, then mentor |
| 16 | Verify synthetic shift definitions (`apply_shift`) use training-only statistics | Explanation & validation | 8 | Written check confirms level (`+0.5`, `+1.0` SD) and scale (`x1.5`, `x2.0`) shifts run on test copies using `train_mean`/`train_std` only. | Mentee peer, then mentor |
| 17 | Run full ETTh1 shift grid (`gamma = 0.01`, 3 origins, 5 scenarios) and log results | Notebook run & validation | 9, 15, 16 | All ETTh1 per-origin and summary tables saved from Colab and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then co-mentor |
| 18 | Interpret predeclared ETTh1 `gamma` sensitivity (`0.005`, `0.01`, `0.02`) | Interpretation | 17 | Summary compares post-shift coverage, mean width and `boundary_rate` across `gamma` without tuning `gamma` on test outcomes. | Mentee peer, then mentor |
| 19 | Interpret ETTh1 rolling coverage, width inflation, excess misses and `recovery_time` caveats | Interpretation | 17 | Note contrasts level vs. scale shift effects on lag-1 LightGBM, explains `24`-step `recovery_time` discreteness, and identifies ACI failure cases. | Mentee peer, then co-mentor |
| 20 | Review Origin-0 rolling-coverage and `alpha_t` plots around the change point | Interpretation | 17 | Annotated interpretation confirms plots match summary tables for `scale` (`x2.0`) and `level` (`+1.0` SD). | Mentee peer, then co-mentor |

## Week 4 (`week-4`): Cross-dataset evaluation, QA and final report

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 21 | Write Week 4 reading notes on Appliances data and ML reproducibility | Reading & notes | none | Notes on Candanedo et al. (2017) and Pineau et al. (2021) cover the 10-minute household dataset and reproducibility checklist items. | Mentee peer, then co-mentor |
| 22 | Run full UCI Appliances benchmark (3 origins, 5 scenarios, `gamma` sensitivity) (pairs welcome) | Notebook run & validation | 17, 18, 21 | Appliances tables generated in Colab using only `date` and `Appliances` (Wh), saved to `results/` and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then mentor |
| 23 | Cross-dataset interpretation: ETTh1 vs. Appliances & synthetic scale-shift negativity caveat | Interpretation | 22 | Analysis contrasts smooth thermal dynamics with spiky nonnegative `Appliances` Wh and explicitly notes negative synthetic scale-shift values below `mean_train`. | Mentee peer, then mentor |
| 24 | QA CSV-upload mode (`csv_mode.py` & Colab Section 7) on valid and invalid CSVs | QA & verification | 8 | Tested on valid (`>= 200` rows) and malformed CSVs (gaps, `< 200` rows, `missing="ffill"`); exported next-step & replay CSVs checked. | Mentee peer, then co-mentor |
| 25 | Final reproducibility QA: fresh Colab `Runtime > Run all` and local `pytest` / `--check` | QA & verification | 22, 24 | Full Colab run completes cleanly, `python -m pytest` passes, and `python tools/build_notebook.py --check` passes. | Mentee peer, then mentor & co-mentor |
| 26 | Report draft: Abstract, Research Question, Related Work, Datasets & Methodology (pairs welcome) | Report | 14, 21 | Sections cover domain differences, licences (`CC BY-ND 4.0` / `CC BY 4.0`), frozen bias design, equations and caveats matching `docs/`. | Mentee peer, then mentor |
| 27 | Report draft: Experimental Protocol, Results, Cross-Dataset & Distribution-Shift Analysis (pairs welcome) | Report | 22, 23 | Every table, figure and per-origin mean +/- SD matches `results/` CSVs with no unsupported statistical significance claims. | Mentee peer, then co-mentor |
| 28 | Report draft: Limitations, Conclusion, References & Final 6-8 Page Audit (pairs welcome) | Report | 26, 27 | Final PDF is 6-8 pages excluding references, matches the notebook and logged CSVs, and every citation matches `RESOURCES.md` / weekly guides. | Mentee peer, then mentor & co-mentor |
