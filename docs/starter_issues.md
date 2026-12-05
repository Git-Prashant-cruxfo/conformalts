# Starter GitHub Issues

28 starter tasks across the four weeks, based on [week1](../week1/README.md), [week2](../week2/README.md),
[week3](../week3/README.md), and [week4](../week4/README.md).
Tasks are unassigned (`unassigned` by design — mentees volunteer via temporary ownership). Every pull request fills in
[pr_explanation_template.md](pr_explanation_template.md), is reviewed first by one mentee, and is then approved by a
mentor (`mentor` or `co-mentor`). Mentees must **not** commit `ConformalTS_Colab.ipynb`.

## Week 1 (`week-1`) — Statistical foundations and data

| # | Title | Week label | Type | Done when | Suggested reviewer role |
|---:|---|---|---|---|---|
| 1 | Verify local venv setup, `pytest`, and Colab notebook access | `week-1` | Notebook QA | `pip install -r requirements.txt` and `python -m pytest` pass locally and `ConformalTS_Colab.ipynb` opens in Colab without errors. | Mentee peer (onboarding) -> Co-mentor |
| 2 | Write Week 1 reading notes on exchangeability and `(n+1)` rank correction | `week-1` | Explain & verify | Four-point notes on Angelopoulos & Bates (2023) and Shafer & Vovk (2008) explain marginal coverage and finite-sample rank bounds. | Mentee peer (theory) -> Mentor |
| 3 | Explain and verify `data.py`: test missing/duplicate/off-grid gaps, break `ffill` locally, and show failure | `week-1` | Explain & verify | Walkthrough + test verifies `load_series()` catches gaps/duplicates and a deliberate future-fill mutation is caught by `test_ffill_imputation_uses_only_past_values`. | Mentee peer (data/testing) -> Mentor |
| 4 | Validate ETTh1 `load_dataset("etth1")` schema and target `OT` summary | `week-1` | Extension / QA | Confirmed script output shows 17,420 hourly rows, zero missing values, and transformer oil temperature `OT` matching [datasets.md](datasets.md). | Mentee peer (data) -> Co-mentor |
| 5 | Explain and verify `rolling_origins()` chronological separation, break ordering locally, and show test failure | `week-1` | Explain & verify | Test + explanation proves `train < val < bias < cal < test` never overlap and a deliberate index overlap fails `test_rolling_origins_are_ordered_non_overlapping_blocks_ending_at_n`. | Mentee peer (leakage review) -> Mentor |
| 6 | Explain and verify `conformal.py`: test `+inf` rank overflow, break `conformal_rank` locally, and show failure | `week-1` | Explain & verify | Explanation + test confirms `ceil((n+1)(1-alpha)) > n` yields `+inf` and removing the overflow check fails `test_radius_is_infinite_when_rank_exceeds_sample_size`. | Mentee peer (math/testing) -> Mentor |
| 7 | Run synthetic exchangeable vs. autocorrelated Split Conformal experiment | `week-1` | Extension | Reproducible run demonstrates ~90% coverage on i.i.d. data and documents empirical under/over-coverage under autocorrelation and shift. | Mentee peer (experiments) -> Co-mentor |

## Week 2 (`week-2`) — Forecasting and calibration

| # | Title | Week label | Type | Done when | Suggested reviewer role |
|---:|---|---|---|---|---|
| 8 | Write Week 2 reading notes on lags, LightGBM, and proper interval scoring | `week-2` | Explain & verify | Structured notes for Hyndman & Koehler (2006), Ke et al. (2017), and Gneiting & Raftery (2007) state one ConformalTS limitation each. | Mentee peer (theory) -> Co-mentor |
| 9 | Explain and verify `models.py`: test lag leakage, break `make_lagged_data` to peek at `y_t`, and show failure | `week-2` | Explain & verify | Walkthrough + test confirms lags are strictly `>= 1` and leaking `series[t]` triggers `test_changing_a_future_value_never_changes_earlier_features`. | Mentee peer (leakage review) -> Mentor |
| 10 | Explain and verify separate bias estimation vs. validation tuning in `experiments.py` | `week-2` | Explain & verify | Test + explanation confirms `n_estimators` uses `origin["val"]` only, frozen bias uses `origin["bias"]`, and reusing calibration fails `test_calibration_values_do_not_reestimate_the_frozen_bias`. | Mentee peer (pipeline) -> Mentor |
| 11 | Audit shared LightGBM forecasts across Gaussian, Split Conformal, and ACI | `week-2` | Explain & verify | Review confirms all three methods use identical `yhat`, calibration block, and test timestamps in `interval_streams`. | Mentee peer (math) -> Mentor |
| 12 | Generate ETTh1 calibration residual histogram and normal Q-Q diagnostic plots | `week-2` | Extension / diagnostics | Notebook diagnostic plots for origin 0 are saved and deviations from normality (skew/tails) are documented for the Gaussian baseline. | Mentee peer (diagnostics) -> Co-mentor |
| 13 | Explain and verify `metrics.py`: test Winkler score and warm-up `NaN`s, break warm-up locally, and show failure | `week-2` | Explain & verify | Explanation + test verifies Winkler interval score signs and confirms zero-padding warm-up breaks `test_rolling_coverage_warmup_is_nan_for_first_window_minus_one_rows`. | Mentee peer (metrics) -> Co-mentor |
| 14 | Run ETTh1 natural holdout baseline and assemble Week 2 mid-term report PDF | `week-2` | Extension / report | Natural holdout results are logged in [experiment_log.md](experiment_log.md) and the 2-3 page mid-term PDF + Colab run pass mentor check. | Mentee peer (report) -> Mentor & Co-mentor |

## Week 3 (`week-3`) — ACI and distribution shift

| # | Title | Week label | Type | Done when | Suggested reviewer role |
|---:|---|---|---|---|---|
| 15 | Write Week 3 reading notes on ACI and conformal inference beyond exchangeability | `week-3` | Explain & verify | Notes on Gibbs & Candes (2021), Zaffran et al. (2022), and Barber et al. (2023) explain bounded `alpha_t` and fixed-score limits. | Mentee peer (theory) -> Mentor |
| 16 | Explain and verify `AdaptiveConformalPredictor`: break predict-before-update locally and show test failure | `week-3` | Explain & verify | Walkthrough + test shows updating before predicting or peeking at `y_t` breaks `test_aci_stream_matches_manual_loop_and_never_uses_current_target`. | Mentee peer (leakage review) -> Mentor |
| 17 | Explain and verify `apply_shift()`: confirm training-only stats, mutate input locally, and show failure | `week-3` | Explain & verify | Review + test confirms `apply_shift` never mutates input arrays and removing `.copy()` fails `test_shifts_use_training_statistics_and_touch_only_the_test_stream`. | Mentee peer (experiments) -> Mentor |
| 18 | Run full ETTh1 shift grid for primary `gamma = 0.01` across all 3 rolling origins | `week-3` | Extension | Per-origin and summary CSVs for natural, level (`+0.5`, `+1.0` SD), and scale (`x1.5`, `x2.0`) scenarios are logged in [experiment_log.md](experiment_log.md). | Mentee peer (experiments) -> Co-mentor |
| 19 | Run predeclared ETTh1 gamma sensitivity checks (`0.005` and `0.02`) | `week-3` | Extension | Sensitivity summary comparing post-shift coverage, width, and `boundary_rate` across all three `gamma` values is recorded without test retuning. | Mentee peer (analysis) -> Mentor |
| 20 | Analyze post-shift coverage deficit, width inflation, excess misses, and `recovery_time` diagnostics | `week-3` | Extension / diagnostics | Written interpretation covers coarse 24-step `recovery_time`, width-vs-coverage trade-offs, and when ACI matches Split Conformal. | Mentee peer (metrics) -> Co-mentor |
| 21 | Produce ETTh1 rolling coverage and `alpha_t` path figures around the shift point | `week-3` | Extension / diagnostics | Notebook plots for `scale` (`x2.0`) and `level` (`+1.0` SD) at origin 0 clearly mark the change point, recovery band, and `alpha_t` curve. | Mentee peer (visualisation) -> Co-mentor |

## Week 4 (`week-4`) — Cross-domain evaluation and final report

| # | Title | Week label | Type | Done when | Suggested reviewer role |
|---:|---|---|---|---|---|
| 22 | Run full UCI Appliances benchmark (`Appliances`, 10-min) with gamma sensitivity | `week-4` | Extension | All 3 origins, 5 scenarios, and `gamma` sensitivity runs complete using only `date` and `Appliances` and are logged in [experiment_log.md](experiment_log.md). | Mentee peer (experiments) -> Mentor |
| 23 | Explain and verify `csv_mode.py`: test short/irregular CSVs and cadence lag fallback, break lag limit locally | `week-4` | Explain & verify | Test + note confirms `default_lags` drops unsupported seasonal lags and relaxing `MIN_TRAIN_ROWS` breaks `test_seasonal_lags_are_dropped_when_the_history_cannot_support_them`. | Mentee peer (testing) -> Co-mentor |
| 24 | End-to-end CSV upload mode QA: column dropdowns, `missing="ffill"`, replay, and CSV export | `week-4` | Extension / QA | Notebook CSV-upload mode tested on valid (`>= 200` rows) and malformed CSVs; exported `conformalts_next_step.csv` and `conformalts_replay.csv` verified. | Mentee peer (notebook QA) -> Co-mentor |
| 25 | Notebook QA: verify `tools/build_notebook.py --check` and full top-to-bottom Colab run | `week-4` | Extension / QA | Fresh Colab `Runtime > Run all` succeeds cleanly, `python -m pytest` passes, and mentor-built notebook passes `--check`. | Mentee peer (reproducibility) -> Mentor & Co-mentor |
| 26 | Report section: draft Abstract, Research Question, Related Work, and Datasets (`ETTh1` vs. `Appliances`) | `week-4` | Report section | Draft covers transformer-temperature vs. household-energy domain distinction, licences, and citations matching [datasets.md](datasets.md). | Mentee peer (theory/writing) -> Co-mentor |
| 27 | Report section: draft Mathematical Methodology and Experimental Protocol | `week-4` | Report section | Draft states LightGBM lag setup, separate bias block, Gaussian/Split/ACI equations, predeclared shifts, and no-guarantee caveats matching [metrics.md](metrics.md). | Mentee peer (math/writing) -> Mentor |
| 28 | Report section: draft Results, Cross-Dataset & Shift Analysis, Limitations, and Final Number Audit | `week-4` | Report section | Every table, figure, and per-origin mean +/- SD matches `results/` CSVs, avoids unsupported significance claims, and fits the 6-8 page PDF limit. | Mentee peer (fact-check) -> Mentor & Co-mentor |
