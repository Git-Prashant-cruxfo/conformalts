import numpy as np
import pytest

from conformalts.models import (
    fit_forecaster,
    forecast_stream,
    make_lagged_data,
    predict_next,
    seasonal_naive_forecast,
)


def test_lag_features_only_use_prior_values():
    features, targets = make_lagged_data([1, 2, 3, 4, 5], lags=(1, 2))
    np.testing.assert_array_equal(features, [[2, 1], [3, 2], [4, 3]])
    np.testing.assert_array_equal(targets, [3, 4, 5])


def test_changing_a_future_value_never_changes_earlier_features():
    values = np.arange(30, dtype=float)
    changed = values.copy()
    changed[20] = 999.0
    f1, _ = make_lagged_data(values, lags=(1, 3))
    f2, _ = make_lagged_data(changed, lags=(1, 3))
    # row r predicts target index r + 3; features of rows predicting indices <= 20 are unchanged
    np.testing.assert_array_equal(f1[: 20 - 3], f2[: 20 - 3])


def test_seasonal_naive_uses_the_daily_lag():
    values = np.arange(100, dtype=float)
    np.testing.assert_array_equal(seasonal_naive_forecast(values, [50, 60], 24), [26.0, 36.0])
    with pytest.raises(ValueError, match="history"):
        seasonal_naive_forecast(values, [10], 24)


def test_predict_next_uses_requested_lag_order():
    class FeatureSum:
        def predict(self, features):
            return features.sum(axis=1)

    assert predict_next(FeatureSum(), [1, 2, 3], lags=(2, 1)) == 5


def test_forecast_stream_equals_one_step_calls_on_truncated_history():
    rng = np.random.default_rng(0)
    values = np.sin(np.arange(200) / 7) + 0.1 * rng.normal(size=200)
    lags = (1, 3, 12)
    model, _ = fit_forecaster(values[:120], lags, n_estimators=30)
    idx = np.arange(150, 160)
    batch = forecast_stream(model, values, idx, lags)
    one_by_one = [predict_next(model, values[:t], lags) for t in idx]
    np.testing.assert_allclose(batch, one_by_one)


def test_forecast_stream_requires_history_and_valid_indices():
    class Zero:
        def predict(self, features):
            return np.zeros(len(features))

    with pytest.raises(ValueError, match="history"):
        forecast_stream(Zero(), np.arange(10.0), [2], (5,))
    with pytest.raises(ValueError, match="inside"):
        forecast_stream(Zero(), np.arange(10.0), [10], (1,))


def test_lightgbm_is_reproducible_with_a_fixed_seed():
    values = np.sin(np.arange(150) / 5)
    a, lags = fit_forecaster(values, (1, 3), random_state=7, n_estimators=20)
    b, _ = fit_forecaster(values, (1, 3), random_state=7, n_estimators=20)
    idx = np.arange(100, 110)
    np.testing.assert_array_equal(forecast_stream(a, values, idx, lags), forecast_stream(b, values, idx, lags))
