"""LightGBM forecasting helpers using only lagged target observations."""

import numpy as np


def _validate_lags(lags):
    lag_values = tuple(lags)
    if not lag_values or any(not isinstance(lag, int) or lag < 1 for lag in lag_values):
        raise ValueError("lags must contain positive integers.")
    if len(set(lag_values)) != len(lag_values):
        raise ValueError("lags must not contain duplicates.")
    return lag_values


def make_lagged_data(values, lags=(1, 24, 168)):
    """Create supervised rows where each feature uses only prior observations."""
    series = np.asarray(values, dtype=float)
    lag_values = _validate_lags(lags)
    if series.ndim != 1 or not np.all(np.isfinite(series)):
        raise ValueError("values must be a finite one-dimensional series.")
    max_lag = max(lag_values)
    if series.size <= max_lag:
        raise ValueError("The series must contain more observations than the largest lag.")
    features = np.column_stack(
        [series[max_lag - lag : series.size - lag] for lag in lag_values]
    )
    targets = series[max_lag:]
    return features, targets


def fit_forecaster(values, lags=(1, 24, 168), random_state=42):
    """Fit the required LightGBM regressor and return (model, lag tuple)."""
    features, targets = make_lagged_data(values, lags)
    try:
        from lightgbm import LGBMRegressor
    except ImportError as error:
        raise ImportError(
            "LightGBM is required; install the project dependencies with "
            "`pip install -r requirements.txt`."
        ) from error
    model = LGBMRegressor(
        objective="regression",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=-1,
        random_state=random_state,
        verbosity=-1,
    )
    model.fit(features, targets)
    return model, tuple(lags)


def predict_next(model, history, lags=(1, 24, 168)):
    """Forecast exactly one next observation from the available history."""
    series = np.asarray(history, dtype=float)
    lag_values = _validate_lags(lags)
    if series.ndim != 1 or not np.all(np.isfinite(series)):
        raise ValueError("history must be a finite one-dimensional series.")
    if series.size < max(lag_values):
        raise ValueError("history must contain at least max(lags) observations.")
    features = np.asarray([[series[-lag] for lag in lag_values]], dtype=float)
    return float(np.asarray(model.predict(features)).reshape(-1)[0])
