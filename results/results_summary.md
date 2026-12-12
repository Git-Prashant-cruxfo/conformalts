# Results Summary

Use this document to explain verified shared results after the reference baseline is approved.

## Exported tables

- `per_origin_interval_metrics.csv`: `dataset`, `origin`, `scenario`, `magnitude`, `change_point`, `method`,
  `is_sensitivity`, `coverage`, `mean_width`, `interval_score`, `pre_coverage`, `post_coverage`, `pre_width`,
  `post_width`, `width_inflation`, `post_coverage_deficit`, `excess_misses`, `recovered`, `recovery_time`,
  `boundary_rate`.
- `point_forecast_metrics.csv`: `dataset`, `origin`, `scenario`, `magnitude`, `change_point`, `forecaster`, `mae`,
  `rmse`.
- `validation_model_selection.csv`: `n_estimators`, `val_rmse`, `dataset`, `origin`, `selected`.
- `summary_across_origins.csv`: `dataset`, `scenario`, `magnitude`, `method`, mean and standard-deviation columns for
  the interval metrics, `n_origins`, `n_recovered` and `recovery_time_mean`.

The columns come directly from `src/conformalts/experiments.py`.

## Interpretation

Compare methods using the same forecasts, frozen bias, calibration block and test timestamps. Report coverage, interval
width and interval score together. Keep every rolling-origin row and report mean and standard deviation across the three
origins.

Do not claim statistical significance from three origins or treat ACI as an automatic winner. Describe the limitations
of exchangeability, synthetic shifts and the bounded ACI update.
