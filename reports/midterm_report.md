# Individual ConformalTS Midterm Progress Report

**Author:** [Your name]

This template is for one student's independent work. Replace every placeholder only with results you personally
produced and understand. Use actual notebook output for every number and interpretation, do not include completed ACI
or distribution-shift results, and do not copy another student's report.

## 1. Project objective and research question

[Explain the research question and why prediction intervals matter in your own words.]

## 2. ETTh1 dataset and experimental protocol

[Describe the `OT` target, hourly sampling, chronological rolling origins, 90% nominal coverage, and the train,
model-selection, bias-estimation, calibration and test blocks.]

## 3. Methods completed in Week 2

[Explain seasonal-naive forecasting, LightGBM with past-only lags, Gaussian residual intervals, Split Conformal
Prediction, the frozen bias block and the untouched calibration block.]

ACI and distribution-shift experiments are **not** completed in this report.

## 4. Personal point-forecasting and interval results

[Insert your verified ETTh1 results.]

| Component | MAE | RMSE | Coverage | Mean width | Interval score |
|---|---:|---:|---:|---:|---:|
| Seasonal naive | | | -- | -- | -- |
| LightGBM | | | -- | -- | -- |
| Gaussian intervals | -- | -- | | | |
| Split Conformal intervals | -- | -- | | | |

## 5. Per-origin metrics and mean +/- standard deviation

[Insert your per-origin values and summary statistics.]

## 6. Residual diagnostics and interpretation

[Describe your histogram and normal Q-Q observations and explain the limitations of Gaussian intervals.]

## 7. Limitations

[Discuss temporal dependence, exchangeability limitations, three rolling origins and the preliminary nature of your
results.]

## 8. Work planned for Weeks 3 and 4

[Describe the collaborative ACI, shift, Appliances and final-report work that follows the midterm.]

## 9. References

[Insert only references actually used in your report.]
