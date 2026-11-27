import numpy as np

from conformalts.models import fit_forecaster, make_lagged_data, predict_next


def test_lag_features_only_use_prior_values():
    features, targets = make_lagged_data([1, 2, 3, 4, 5], lags=(1, 2))
    np.testing.assert_array_equal(features, np.array([[2, 1], [3, 2], [4, 3]]))
    np.testing.assert_array_equal(targets, np.array([3, 4, 5]))


def test_predict_next_uses_requested_lag_order():
    class FixedFeatureSum:
        def predict(self, features):
            return features.sum(axis=1)

    assert predict_next(FixedFeatureSum(), [1, 2, 3], lags=(2, 1)) == 5


def test_lightgbm_forecaster_fits_and_predicts_next_value():
    values = np.sin(np.arange(60) / 5)
    model, lags = fit_forecaster(values, lags=(1, 3), random_state=7)
    prediction = predict_next(model, values, lags)
    assert np.isfinite(prediction)
