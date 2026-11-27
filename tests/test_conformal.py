import numpy as np
import pytest

from conformalts.conformal import (
    AdaptiveConformalPredictor,
    aci,
    gaussian_interval,
    split_conformal,
)


def test_split_conformal_uses_finite_sample_rank():
    lower, upper = split_conformal([1, 2, 3, 4], [10], alpha=0.2)
    np.testing.assert_array_equal(lower, np.array([6.0]))
    np.testing.assert_array_equal(upper, np.array([14.0]))


def test_split_conformal_rejects_empty_calibration():
    with pytest.raises(ValueError, match="non-empty"):
        split_conformal([], [1], alpha=0.1)


def test_gaussian_interval_is_symmetric_about_bias_corrected_prediction():
    lower, upper = gaussian_interval([-1, 1], 10.0, alpha=0.2)
    assert lower < 10 < upper
    assert lower + upper == pytest.approx(20.0)


def test_aci_warmup_and_update_use_only_past_errors():
    actual = np.array([0.0, 0.0, 10.0, 10.0])
    predictions = np.zeros(4)
    lower, upper = aci(actual, predictions, alpha=0.2, gamma=0.1, window=2)
    assert np.isnan(lower[:2]).all()
    assert np.isfinite(lower[2:]).all()
    assert lower[2] == pytest.approx(-0.0)
    assert lower[3] < lower[2]


def test_aci_state_updates_after_observed_miss():
    state = AdaptiveConformalPredictor([1, 1], alpha=0.1, gamma=0.05, window=2)
    lower, upper = state.predict(0.0)
    assert state.update(10.0, 0.0, lower, upper) is False
    assert state.alpha_t == pytest.approx(0.055)
