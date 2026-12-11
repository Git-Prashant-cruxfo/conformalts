# Datasets

Raw data is downloaded at run time (`conformalts.datasets.load_dataset`) and is never committed to Git.
Check each licence before redistributing data.

## 1. ETTh1 (primary benchmark)

| Item | Value |
|---|---|
| Source | https://github.com/zhouhaoyi/ETDataset (`ETT-small/ETTh1.csv`) |
| Application | **Electricity transformer temperature** (not electricity consumption) |
| Target | `OT`, oil temperature, degrees Celsius |
| Frequency | hourly (observed regular, no gaps or duplicates) |
| Observations | 17,420 (2016-07-01 to 2018-06-26) |
| Preprocessing | none beyond strict validation; the other load columns are ignored |
| Seasonal period / lags | 24 / `(1, 2, 3, 6, 12, 24, 48, 168)` |
| Rolling-coverage window | 24 observations (one day) |
| Licence | See the ETDataset repository; verify before redistribution |
| Citation | Zhou et al., *Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting*, AAAI 2021 |

## 2. UCI Appliances Energy Prediction (second domain)

| Item | Value |
|---|---|
| Source | https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction (file `energydata_complete.csv`) |
| Application | Appliance energy use in a low-energy house |
| Timestamp / target | `date` / `Appliances`, Wh |
| Frequency | 10 minutes (observed regular, no gaps or duplicates) |
| Observations | 19,735 (2016-01-11 17:00 to 2016-05-27 18:00) |
| Preprocessing | only the timestamp and target columns are used; no exogenous variables |
| Seasonal period / lags | 144 / `(1, 2, 6, 12, 36, 72, 144, 1008)` |
| Rolling-coverage window | 144 observations (one day) |
| Licence | CC BY 4.0 |
| Citation | Candanedo et al. (2017), Energy and Buildings 140, 81-97; Candanedo (2017), UCI ML Repository, doi:10.24432/C5VC8G |

The loader tries the UCI download first and then a GitHub mirror of the same file (Candanedo's data repository). If both
fail, download `energydata_complete.csv` by hand and pass it with `source=`.

ETTh2 may be added as an optional extra benchmark, but never in place of the Appliances dataset.

## Splits (per rolling origin)

| Dataset | Train | Model selection | Bias estimation | Calibration | Test | Origins |
|---|---:|---:|---:|---:|---:|---|
| ETTh1 | 8,000 | 500 | 500 | 1,000 | 2,000 | 3, evenly spaced, last ends at the series end |
| Appliances | 9,000 | 750 | 750 | 1,500 | 3,000 | 3, evenly spaced, last ends at the series end |

The configured validation segment is split chronologically in half: model selection first, bias estimation second. The bias is frozen before calibration scores are computed. Exact time boundaries are printed by the notebook for every origin. Sizes and lags are initial configurations kept in `src/conformalts/config.py`; validate them against the history and record any change in the experiment log.

## CSV upload mode (your own series)

The notebook's CSV mode takes **one** CSV file with one timestamp column and one numeric target column at a regular
sampling frequency (at least 200 observations). Choose both columns from dropdowns; the notebook preselects likely
timestamp and numeric columns from the first 50 rows, but the selections remain yours to confirm.

### Standard CSV upload test

The common test for every mentee uses the UCI Appliances Energy Prediction dataset, not a separately searched dataset:

1. Download `energydata_complete.csv` from the
   [official UCI dataset page](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction).
2. Upload the original file unchanged in Section 7.
3. Choose `date` as the timestamp column and `Appliances` as the numeric target column.
4. Leave the frequency field blank; the notebook should infer the 10-minute sampling frequency.
5. Use the default option that rejects missing values.
6. Confirm that the file contains 19,735 observations and that the notebook exports
   `conformalts_next_step.csv` and `conformalts_replay.csv`.

For the invalid-file test, make a copy of the original file and retain only the header and first 150 data rows. Upload
that shortened copy and verify that Section 7 rejects it because it has fewer than 200 observations. Keep the original
CSV unchanged.

This standard upload test is a Week 4 CSV-mode exercise. It is separate from the core research benchmark experiments,
which use the fixed ETTh1 and Appliances configurations described above. After completing the common test, a student
may optionally try another regular-frequency series with a timestamp column, a numeric target column and at least 200
observations.

* **Rejected, with the reason shown:** missing columns, identical columns, unparseable timestamps, non-numeric or
  infinite targets, duplicate timestamps, irregular or gappy timestamps, missing target values, too little history.
* **Missing data:** rejected by default. `missing="ffill"` is the only repair offered: it carries the last *past*
  value forward and never uses later data; the number of filled values is reported.
* **Lags (benchmarks keep their pre-declared lags above):** chosen from the sampling step. Always 1, 2, 3; for sub-daily
  data that divides a day, also a quarter day, half a day, one day, two days and one week; for daily or slower data,
  1, 2 and 4 weeks and the annual period. A lag `L` is used only if the training block has at least `3L` observations
  and at least 30 training rows remain, so short histories fall back to shorter lags (down to lag 1, or an error below
  31 training observations). Pass `lags=` to override.
* **Workflow:** chronological train / bias-estimation / calibration / historical replay split (default 60% / 10% /
  15% / 15%). LightGBM is fitted on training only; the forecast bias is estimated on its own earlier block and
  frozen before calibration scores are computed. Each ACI interval is built before its target is revealed and ACI is
  updated only afterwards; the final ACI state then gives the next-observation forecast with Gaussian, Split
  Conformal and ACI intervals, exported as CSV.
* **Limits:** one next-step interval does not guarantee coverage for an arbitrary series, and ACI cannot adapt to
  future values it has not been given feedback on.
