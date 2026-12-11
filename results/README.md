# Results

GitHub is the permanent record for verified experiment results. The notebook's research mode exports four CSV files:

| File | Contents |
|---|---|
| `per_origin_interval_metrics.csv` | One row per dataset, rolling origin, scenario and interval method. |
| `point_forecast_metrics.csv` | One row per dataset, rolling origin, scenario and point forecaster. |
| `validation_model_selection.csv` | LightGBM validation RMSE for each candidate `n_estimators` and the selected value. |
| `summary_across_origins.csv` | Mean, standard deviation and count summaries across the three rolling origins. |

[results_summary.md](results_summary.md) explains the files and records accepted interpretation.
[figures/README.md](figures/README.md) defines the reviewed plot archive.

Add only values produced by a logged run and link the run in the
[experiment log](../docs/experiment_log.md). Keep per-origin rows alongside mean and standard-deviation summaries.
Do not commit raw downloaded datasets, unnecessary intermediate files or hand-edited copies of these exports.
