"""Central, pre-declared experiment configuration.

Every value here is fixed before the final test results are inspected. Change a
value only through a reviewed pull request, and record the reason in the experiment log.
"""

from dataclasses import dataclass

ALPHA = 0.10                      # nominal miscoverage: 90% prediction intervals
GAMMA_PRIMARY = 0.01              # primary ACI step size
GAMMA_SENSITIVITY = (0.005, 0.02)  # sensitivity checks, declared in advance
N_ORIGINS = 3                     # chronological rolling origins per dataset
CHANGE_POINT_FRACTION = 0.5       # shift starts halfway through the test stream
LEVEL_SHIFTS = (0.5, 1.0)         # offsets, in units of the training standard deviation
SCALE_SHIFTS = (1.5, 2.0)         # multipliers on deviations from the training mean
RECOVERY_BAND = (0.85, 0.95)      # trailing one-day coverage band used for recovery time

# LightGBM: fixed settings. Only n_estimators is selected on the first validation block.
LGBM_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": -1,
    "random_state": 42,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 1,
    "verbosity": -1,
}
N_ESTIMATORS_GRID = (100, 300)


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    timestamp_col: str
    target_col: str
    frequency: str            # pandas frequency string
    seasonal_period: int      # one day, in observations
    lags: tuple               # LightGBM lag set, in observations
    window: int               # rolling-coverage window: one day, in observations
    train_size: int
    val_size: int
    cal_size: int
    test_size: int
    description: str
    urls: tuple               # tried in order
    citation: str
    licence: str
    units: str


DATASETS = {
    "etth1": DatasetSpec(
        key="etth1",
        name="ETTh1 (Electricity Transformer Temperature, hourly)",
        timestamp_col="date",
        target_col="OT",
        frequency="h",
        seasonal_period=24,
        lags=(1, 2, 3, 6, 12, 24, 48, 168),
        window=24,
        train_size=8000,
        val_size=1000,
        cal_size=1000,
        test_size=2000,
        description="Transformer oil temperature (target OT). Not an electricity-consumption series.",
        urls=("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",),
        citation="Zhou et al., Informer: Beyond Efficient Transformer for Long Sequence "
                 "Time-Series Forecasting, AAAI 2021. Data: https://github.com/zhouhaoyi/ETDataset",
        licence="See the licence in the ETDataset repository and verify it before redistributing the data.",
        units="degrees Celsius",
    ),
    "appliances": DatasetSpec(
        key="appliances",
        name="UCI Appliances Energy Prediction (10-minute)",
        timestamp_col="date",
        target_col="Appliances",
        frequency="10min",
        seasonal_period=144,
        lags=(1, 2, 6, 12, 36, 72, 144, 1008),
        window=144,
        train_size=9000,
        val_size=1500,
        cal_size=1500,
        test_size=3000,
        description="Energy use of appliances in a low-energy house; only the timestamp and target are used.",
        urls=(
            "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
            "https://raw.githubusercontent.com/LuisM78/Appliances-energy-prediction-data/master/energydata_complete.csv",
        ),
        citation="Candanedo, Feldheim and Deramaix (2017), Energy and Buildings 140, 81-97, "
                 "doi:10.1016/j.enbuild.2017.01.083. Dataset: Candanedo (2017), UCI ML Repository, "
                 "doi:10.24432/C5VC8G.",
        licence="CC BY 4.0",
        units="Wh",
    ),
}
