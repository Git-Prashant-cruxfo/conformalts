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

| Dataset | Train | Validation | Calibration | Test | Origins |
|---|---|---|---|---|---|
| ETTh1 | 8,000 | 1,000 | 1,000 | 2,000 | 3, evenly spaced, last ends at the series end |
| Appliances | 9,000 | 1,500 | 1,500 | 3,000 | 3, evenly spaced, last ends at the series end |

Exact time boundaries are printed by the notebook for every origin. Sizes and lags are initial configurations kept
in `src/conformalts/config.py`; validate them against the history and record any change in the experiment log.
