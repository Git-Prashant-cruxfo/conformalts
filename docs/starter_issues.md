# Starter GitHub Issues

34 starter tasks across the four weeks, based on [week1](../week1/README.md), [week2](../week2/README.md),
[week3](../week3/README.md) and [week4](../week4/README.md). Tasks are unassigned: mentees volunteer by commenting on an
issue, and ownership is temporary. Every pull request fills in [pr_explanation_template.md](pr_explanation_template.md),
is reviewed first by one mentee, and is then approved by a mentor (`mentor` or `co-mentor`).

**Working rules for every issue**
- **Notebook:** mentees do **not** commit `ConformalTS_Colab.ipynb`; only mentors regenerate it before a merge.
- **Where results go:** commit CSVs to `results/` and figures to `docs/figures/`, and add one entry per run to
  [experiment_log.md](experiment_log.md) (date, commit hash, configuration, result). Commit only results from a logged run.
- **Dependencies:** an issue listed under "Depends on" starts only after those issues are merged.
- **Pairs:** issues marked "pairs welcome" can have two owners. Mid-term and report issues should have two.

## Week 1 (`week-1`): Statistical foundations and data

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 1 | Verify local setup: `pip install -r requirements.txt`, `python -m pytest`, and open the notebook in Colab | Notebook QA | none | Both commands pass locally and `ConformalTS_Colab.ipynb` opens in Colab without errors (screenshot or note in the PR). | Mentee peer, then co-mentor |
| 2 | Write Week 1 reading notes on exchangeability and the `(n+1)` rank correction | Explain and verify | none | Four-point notes on Angelopoulos and Bates (2023) and Shafer and Vovk (2008) explain marginal coverage and the finite-sample rank bound. | Mentee peer, then mentor |
| 3 | Explain and verify `data.py`: gaps, duplicates and `ffill` | Explain and verify | 1 | Walkthrough plus a test show `load_series()` catches gaps and duplicates; a deliberate future-fill change is caught by `test_ffill_imputation_uses_only_past_values`. | Mentee peer, then mentor |
| 4 | Validate `load_dataset("etth1")` and the target `OT` | Extension | 1 | Script output shows 17,420 hourly rows, no missing values and the `OT` summary, matching [datasets.md](datasets.md). | Mentee peer, then co-mentor |
| 5 | Explain and verify `rolling_origins()` and chronological separation | Explain and verify | 1 | Explanation shows the blocks `train < val < bias < cal < test` never overlap; a deliberate overlap fails `test_rolling_origins_are_ordered_non_overlapping_blocks_ending_at_n`. | Mentee peer, then mentor |
| 6 | Explain and verify `conformal_radius`: the `+inf` case | Explain and verify | 2 | Explanation shows `ceil((n+1)(1-alpha)) > n` gives `+inf`; removing the `rank > values.size` check in `conformal_radius` fails `test_radius_is_infinite_when_rank_exceeds_sample_size`. | Mentee peer, then mentor |
| 7 | Run a synthetic exchangeable versus autocorrelated Split Conformal experiment | Extension | 2, 6 | A reproducible run shows about 90% coverage on i.i.d. data and documents the under- or over-coverage under autocorrelation and shift, logged in [experiment_log.md](experiment_log.md). | Mentee peer, then co-mentor |

## Week 2 (`week-2`): Forecasting and calibration

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 8 | Write Week 2 reading notes on lags, LightGBM and interval scoring | Explain and verify | none | Notes on Hyndman and Koehler (2006), Ke et al. (2017) and Gneiting and Raftery (2007) state one limitation each for ConformalTS. | Mentee peer, then co-mentor |
| 9 | Explain and verify `models.py`: lag leakage | Explain and verify | 3 | Walkthrough shows all lags are at least 1; leaking `series[t]` into a feature fails `test_changing_a_future_value_never_changes_earlier_features`. | Mentee peer, then mentor |
| 10 | Explain and verify the separate bias block in `experiments.py` | Explain and verify | 5, 6 | In their own words the mentee explains why `n_estimators` is chosen on the validation block only and the bias is frozen from the bias block; a deliberate bias re-estimation on calibration residuals fails `test_calibration_values_do_not_reestimate_the_frozen_bias`. (Optional: add a test that the validation block alone drives model selection.) | Mentee peer, then mentor |
| 11 | Audit shared forecasts across Gaussian, Split Conformal and ACI | Explain and verify | 9 | Review confirms all three methods use the same `yhat`, calibration block and test timestamps in `interval_streams`. | Mentee peer, then mentor |
| 12 | Make the residual histogram and normal Q-Q plot for ETTh1 | Extension | 9 | Figures for origin 0 are saved to `docs/figures/` and the deviations from normality (skew, tails) are documented for the Gaussian baseline. | Mentee peer, then co-mentor |
| 13 | Explain and verify `metrics.py`: Winkler score and the rolling-coverage warm-up | Explain and verify | none | Explanation checks the interval-score signs; padding the warm-up with zeros fails `test_rolling_coverage_warmup_is_nan_for_first_window_minus_one_rows`. | Mentee peer, then co-mentor |
| 14 | Run the ETTh1 natural-holdout baseline | Extension | 9, 10, 11 | Results saved to `results/` and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then mentor |
| 15 | Mid-term submission: 2-3 page progress report PDF and a working notebook run (two owners) | Report | 12, 13, 14 | The PDF and a working Colab run with preliminary results are submitted and pass a mentor check. | Mentee peer, then mentor and co-mentor |

## Week 3 (`week-3`): ACI and distribution shift

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 16 | Write Week 3 reading notes on ACI and conformal inference beyond exchangeability | Explain and verify | none | Notes on Gibbs and Candes (2021), Zaffran et al. (2022) and Barber et al. (2023) explain the bounded `alpha_t` and why scores stay fixed in the primary comparison. | Mentee peer, then mentor |
| 17 | Explain and verify `AdaptiveConformalPredictor`: predict before update | Explain and verify | 6, 16 | Walkthrough shows that updating before predicting, or using the current target, breaks `test_aci_stream_matches_manual_loop_and_never_uses_current_target`. | Mentee peer, then mentor |
| 18 | Explain and verify `apply_shift()` and where its inputs come from | Explain and verify | 5 | Mentee checks the shift formulas, shows the input array is never mutated (setting `copy=True` to `copy=False` fails `test_shifts_use_training_statistics_and_touch_only_the_test_stream`), and reviews line 123 of `experiments.py`, where `train_mean` and `train_std` are computed from the training block only. | Mentee peer, then mentor |
| 19 | Run the full ETTh1 shift grid for `gamma = 0.01` on all 3 rolling origins | Extension | 14, 17, 18 | Per-origin and summary CSVs for natural, level (+0.5, +1.0 SD) and scale (x1.5, x2.0) scenarios are in `results/` and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then co-mentor |
| 20 | Run the predeclared `gamma` sensitivity checks (0.005 and 0.02) on ETTh1 | Extension | 19 | A summary compares post-shift coverage, width and `boundary_rate` across the three gamma values; gamma is not retuned on test results. | Mentee peer, then mentor |
| 21 | Analyse post-shift coverage deficit, width inflation, excess misses and `recovery_time` | Extension | 19 | A written interpretation covers the one-day recovery window (24 steps on ETTh1), the width-versus-coverage trade-off and cases where ACI matches Split Conformal. | Mentee peer, then co-mentor |
| 22 | Make rolling-coverage and `alpha_t` figures around the shift point | Extension | 19 | Figures for the scale (x2.0) and level (+1.0 SD) cases at origin 0 are saved to `docs/figures/` and mark the change point and recovery band. | Mentee peer, then co-mentor |

## Week 4 (`week-4`): Cross-dataset evaluation and final report

| # | Title | Type | Depends on | Done when | Suggested reviewer |
|---:|---|---|---|---|---|
| 23 | Run the full UCI Appliances benchmark with gamma sensitivity (pairs welcome) | Extension | 19, 20 | All 3 origins, 5 scenarios and the gamma runs complete using only `date` and `Appliances`, saved to `results/` and logged in [experiment_log.md](experiment_log.md). | Mentee peer, then mentor |
| 24 | Explain and verify `csv_mode.py`: short histories and the lag fallback | Explain and verify | 9 | Note shows `default_lags` drops lags the history cannot support; relaxing `MIN_TRAIN_ROWS` fails `test_seasonal_lags_are_dropped_when_the_history_cannot_support_them`. | Mentee peer, then co-mentor |
| 25 | QA CSV upload mode: dropdowns, `ffill`, replay and CSV export | Extension | 24 | Tested on valid files (at least 200 rows) and on malformed ones; `conformalts_next_step.csv` and `conformalts_replay.csv` are checked. | Mentee peer, then co-mentor |
| 26 | Notebook QA: `build_notebook.py --check` and a full top-to-bottom Colab run (two owners) | Notebook QA | 23, 25 | A fresh Colab "Run all" succeeds, `python -m pytest` passes and a mentor-built notebook passes `--check`. | Mentee peer, then mentor and co-mentor |
| 27 | Report: Abstract, Research Question and Related Work (pairs welcome) | Report | 16 | Draft matches the reading notes and the citations in [RESOURCES.md](../RESOURCES.md). | Mentee peer, then co-mentor |
| 28 | Report: Datasets (ETTh1 versus Appliances) | Report | 4 | Draft covers the transformer-temperature versus household-energy domains, licences and citations matching [datasets.md](datasets.md). | Mentee peer, then co-mentor |
| 29 | Report: Mathematical Methodology | Report | 17 | Draft states the LightGBM lag setup, the separate bias block and the Gaussian, Split and ACI equations, with the no-guarantee caveats from [metrics.md](metrics.md). | Mentee peer, then mentor |
| 30 | Report: Experimental Protocol | Report | 19 | Draft states the rolling origins, predeclared shifts, gamma values and validation-only selection, matching `config.py` and [metrics.md](metrics.md). | Mentee peer, then mentor |
| 31 | Report: Results and Cross-Dataset Comparison (pairs welcome) | Report | 23 | Every table and per-origin mean and SD matches the CSVs in `results/`; no unsupported significance claims. | Mentee peer, then mentor |
| 32 | Report: Distribution-Shift Analysis | Report | 21, 22, 23 | Draft interprets the shift results on both datasets, with figures from `docs/figures/`. | Mentee peer, then co-mentor |
| 33 | Report: Limitations, Conclusion and References | Report | 27 | Draft states that split conformal needs exchangeability and that ACI's long-run coverage does not mean coverage at each step; references match [RESOURCES.md](../RESOURCES.md). | Mentee peer, then mentor |
| 34 | Final number and page audit of the report | Report | 27-33 | Every number matches `results/`, the PDF is 6-8 pages excluding references, and the notebook and the report describe the same method. | Mentee peer, then mentor and co-mentor |
