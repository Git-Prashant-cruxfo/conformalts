# Results Summary

This file is the concise interpretation layer for the primary experiment table in
[primary_results.csv](primary_results.csv). The table contains verified per-origin measurements; it is intentionally
empty until a logged run produces actual results.

## Primary experiment table

Each row should identify the dataset, method, scenario, magnitude, rolling origin, gamma where applicable, nominal
coverage, empirical coverage, mean interval width, Winkler interval score, point-forecast metrics and the run or commit
reference. The column names follow the implementation in `src/conformalts/experiments.py` and
`src/conformalts/metrics.py`.

Detailed run metadata and corrections belong in the [experiment log](../docs/experiment_log.md). Figures belonging to
the shared evidence record should be archived according to [figures/README.md](figures/README.md).

## Verified findings

_No results are recorded yet. Add findings only after the corresponding values are reproduced and logged._

## Gaussian, Split Conformal and ACI

Compare the three interval methods using the same forecasts, frozen bias, calibration block and test timestamps.
Report coverage, mean width and interval score together; do not use one metric in isolation.

## Per-origin and aggregate reporting

Keep every rolling-origin row. Summaries should report mean and standard deviation across the three origins. Three
origins do not support claims of statistical significance or universal method rankings.

## Limitations and interpretation cautions

- Temporal dependence and distribution shifts can violate exchangeability assumptions.
- Controlled level and scale shifts are synthetic stress tests, not claims about exact real-world change processes.
- ACI adapts online but does not guarantee step-by-step coverage.
- Gamma, lags, shift sizes and split sizes must not be selected using test-set results.
- ACI recovery time is a coarse descriptive diagnostic, especially with a 24-step rolling window.
