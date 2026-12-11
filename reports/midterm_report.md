# ConformalTS Midterm Progress Report

**Target length:** 2-3 pages when exported to PDF. This is a shared team draft; replace placeholders only with verified
results from the logged Week 2 experiment.

## 1. Project objective and research question

[Insert a concise description of the ConformalTS research question and why prediction intervals matter.]

## 2. ETTh1 dataset and experimental protocol

[Insert verified details for the ETTh1 `OT` target, hourly sampling, chronological rolling origins, 90% nominal
coverage, and the train, model-selection, bias-estimation, calibration and test blocks.]

## 3. Methods completed by the end of Week 2

[Describe seasonal-naive forecasting, LightGBM with past-only lags, Gaussian residual intervals, Split Conformal
Prediction, the frozen bias-estimation block and untouched calibration block.]

ACI and distribution-shift experiments are **not** completed in this report.

## 4. Preliminary point-forecasting and prediction-interval results

[Insert verified ETTh1 results]

| Component | MAE | RMSE | Coverage | Mean width | Interval score |
|---|---:|---:|---:|---:|---:|
| Seasonal naive | | | -- | -- | -- |
| LightGBM | | | -- | -- | -- |
| Gaussian intervals | -- | -- | | | |
| Split Conformal intervals | -- | -- | | | |

## 5. Per-origin metrics and mean +/- standard deviation

[Insert per-origin values and summary statistics from the logged run.]

## 6. Residual diagnostics and interpretation

[Insert verified histogram and normal Q-Q observations. Explain limitations without claiming that a method is
universally superior.]

## 7. Limitations

[Discuss temporal dependence, exchangeability limitations, only three rolling origins and the preliminary nature of the
results.]

## 8. Work planned for Weeks 3 and 4

[Describe planned ACI and distribution-shift work for Week 3, and Appliances, cross-dataset analysis and final reporting
for Week 4.]

## 9. References

[Insert only references actually used in the report.]
