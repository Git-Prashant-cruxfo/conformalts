"""Point forecasters: seasonal naive and LightGBM on past-only lag features."""

import numpy as np

from .config import LGBM_PARAMS


def _validate_lags(lags):
    lag_values = tuple(int(lag) for lag in lags)
    if not lag_values or any(lag < 1 for lag in lag_values):
        raise ValueError("lags must contain positive integers.")
    if len(set(lag_values)) != len(lag_values):
        raise ValueError("lags must not contain duplicates.")
    return lag_values


def _values(series, name="values"):
    array = np.asarray(series, dtype=float)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite one-dimensional series.")
    return array


def seasonal_naive_forecast(values, indices, period):
    """yhat[t] = values[t - period] for each index t; uses only past observations."""
    series = _values(values)
    idx = np.asarray(indices, dtype=int)
    if period < 1:
        raise ValueError("period must be a positive integer.")
    if idx.size and (idx.min() - period < 0 or idx.max() >= series.size):
        raise ValueError("indices need a full seasonal period of history and must lie inside the series.")
    return series[idx - period]


def make_lagged_data(values, lags=(1, 24, 168)):
    """Supervised rows where each feature is a strictly earlier observation."""
    series = _values(values)
    lag_values = _validate_lags(lags)
    max_lag = max(lag_values)
    if series.size <= max_lag:
        raise ValueError("The series must contain more observations than the largest lag.")
    features = np.column_stack([series[max_lag - lag: series.size - lag] for lag in lag_values])
    return features, series[max_lag:]


def fit_forecaster(values, lags=(1, 24, 168), random_state=None, n_estimators=None, params=None):
    """Fit LightGBM on a training segment only; return (model, lag tuple)."""
    features, targets = make_lagged_data(values, lags)
    try:
        from lightgbm import LGBMRegressor
    except ImportError as error:
        raise ImportError("LightGBM is required: pip install -r requirements.txt") from error
    settings = {**LGBM_PARAMS, **(params or {})}
    if random_state is not None:
        settings["random_state"] = random_state
    settings["n_estimators"] = n_estimators if n_estimators is not None else settings.get("n_estimators", 200)
    model = LGBMRegressor(**settings)
    model.fit(features, targets)
    return model, tuple(lags)


def forecast_stream(model, values, indices, lags):
    """One-step forecasts for the given absolute indices.

    Row t uses values[t - lag] with lag >= 1, so values at or after t never enter
    forecast t. This equals calling ``predict_next`` on the truncated history.
    """
    series = _values(values)
    lag_values = _validate_lags(lags)
    idx = np.asarray(indices, dtype=int)
    if idx.size == 0:
        raise ValueError("indices must not be empty.")
    if idx.min() - max(lag_values) < 0 or idx.max() >= series.size:
        raise ValueError("indices need max(lags) observations of history and must lie inside the series.")
    features = np.column_stack([series[idx - lag] for lag in lag_values])
    return np.asarray(model.predict(features), dtype=float).reshape(-1)


def predict_next(model, history, lags=(1, 24, 168)):
    """Forecast exactly one next observation from the available history."""
    series = _values(history, "history")
    lag_values = _validate_lags(lags)
    if series.size < max(lag_values):
        raise ValueError("history must contain at least max(lags) observations.")
    features = np.asarray([[series[-lag] for lag in lag_values]], dtype=float)
    return float(np.asarray(model.predict(features)).reshape(-1)[0])
