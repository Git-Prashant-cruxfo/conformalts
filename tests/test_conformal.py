import numpy as np
import pytest

from conformalts.conformal import (
    AdaptiveConformalPredictor,
    aci_stream,
    calibration_stats,
    conformal_radius,
    conformal_rank,
    estimate_bias,
    gaussian_interval,
    split_conformal,
)

BIAS_RESIDUALS = np.array([1.0, 2.0, 3.0, 4.0])  # independent earlier block; bias 2.5
CAL = np.array([1.0, 2.0, 3.0, 4.0])             # untouched calibration scores around fixed bias
BIAS = 2.5


def test_bias_is_estimated_from_a_separate_block():
    assert estimate_bias(BIAS_RESIDUALS) == pytest.approx(2.5)
    fixed_bias, scores = calibration_stats(CAL, BIAS)
    assert fixed_bias == pytest.approx(2.5)
    np.testing.assert_allclose(scores, [1.5, 0.5, 0.5, 1.5])


def test_calibration_values_do_not_reestimate_the_frozen_bias():
    bias1, _ = calibration_stats([1.0, 2.0, 3.0], 0.25)
    bias2, _ = calibration_stats([100.0, -50.0, 3.0], 0.25)
    assert bias1 == bias2 == 0.25


def test_finite_sample_rank_correction():
    assert conformal_rank(4, 0.2) == 4
    assert conformal_rank(9, 0.1) == 9
    assert conformal_rank(99, 0.1) == 90


def test_split_conformal_uses_fixed_bias_and_order_statistic():
    lower, upper = split_conformal(CAL, BIAS, [10.0], alpha=0.2)
    np.testing.assert_allclose(lower, [10 + BIAS - 1.5])
    np.testing.assert_allclose(upper, [10 + BIAS + 1.5])


def test_radius_is_infinite_when_rank_exceeds_sample_size():
    assert conformal_rank(3, 0.1) == 4
    assert conformal_radius([1.0, 2.0, 3.0], 0.1) == float("inf")
    lower, upper = split_conformal([1.0, 2.0, 3.0], 0.0, [5.0], alpha=0.1)
    assert lower[0] == -np.inf and upper[0] == np.inf


def test_gaussian_interval_uses_fixed_bias_and_calibration_scale():
    residuals = np.array([-1.0, 1.0, 3.0, 5.0])
    lower, upper = gaussian_interval(residuals, 2.0, 10.0, alpha=0.1)
    sigma = np.sqrt(20 / 3)
    z = 1.6448536269514722
    assert (lower + upper) / 2 == pytest.approx(12.0)
    assert (upper - lower) / 2 == pytest.approx(z * sigma)


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        split_conformal([], 0.0, [1], alpha=0.1)
    with pytest.raises(ValueError, match="alpha"):
        split_conformal(CAL, BIAS, [1], alpha=1.0)
    with pytest.raises(ValueError, match="finite"):
        split_conformal([1.0, np.nan], BIAS, [1], alpha=0.1)
    with pytest.raises(ValueError, match="one-dimensional"):
        gaussian_interval(np.ones((2, 2)), BIAS, 1.0, alpha=0.1)
    with pytest.raises(ValueError, match="bias"):
        split_conformal(CAL, np.nan, [1], alpha=0.1)
    with pytest.raises(ValueError, match="gamma"):
        AdaptiveConformalPredictor(CAL, BIAS, alpha=0.1, gamma=0.0)


def _state(n=20, alpha=0.1, gamma=0.05):
    rng = np.random.default_rng(0)
    return AdaptiveConformalPredictor(rng.normal(size=n), 0.0, alpha, gamma)


def test_aci_alpha_after_a_miss():
    state = _state()
    lower, upper = state.predict(0.0)
    assert state.update(upper + 100.0) is False
    assert state.alpha_t == pytest.approx(0.1 + 0.05 * (0.1 - 1.0))


def test_aci_alpha_after_a_covered_observation():
    state = _state()
    state.predict(0.0)
    assert state.update(state.bias) is True
    assert state.alpha_t == pytest.approx(0.1 + 0.05 * 0.1)


def test_aci_predicts_before_observing_and_updates_after():
    state = _state()
    with pytest.raises(RuntimeError, match="predict"):
        state.update(1.0)
    state.predict(0.0)
    with pytest.raises(RuntimeError, match="update"):
        state.predict(0.0)
    state.update(0.0)
    state.predict(0.0)


def test_aci_alpha_is_projected_and_boundary_hits_recorded():
    state = _state(n=9, alpha=0.1, gamma=0.5)
    for _ in range(5):
        state.predict(0.0)
        state.update(1e6)
    assert state.alpha_t == pytest.approx(1 / 10)
    assert state.boundary_hits >= 1 and 0 < state.boundary_rate <= 1
    lower, upper = state.predict(0.0)
    assert np.isfinite(lower) and np.isfinite(upper)


def test_aci_and_split_use_the_same_initial_calibration_scores():
    rng = np.random.default_rng(3)
    residuals = rng.normal(size=50)
    bias = 0.17
    state = AdaptiveConformalPredictor(residuals, bias, alpha=0.1, gamma=0.01)
    lower, upper = state.predict(0.0)
    s_lower, s_upper = split_conformal(residuals, bias, [0.0], alpha=0.1)
    assert lower == pytest.approx(s_lower[0]) and upper == pytest.approx(s_upper[0])


def test_aci_stream_matches_manual_loop_and_never_uses_current_target():
    rng = np.random.default_rng(1)
    residuals, bias = rng.normal(size=40), 0.3
    pred, obs = rng.normal(size=30), rng.normal(size=30)
    base = aci_stream(residuals, bias, pred, obs, 0.1, 0.02)
    obs2 = obs.copy()
    obs2[10] += 50.0
    changed = aci_stream(residuals, bias, pred, obs2, 0.1, 0.02)
    np.testing.assert_array_equal(base["lower"][:11], changed["lower"][:11])
    np.testing.assert_array_equal(base["upper"][:11], changed["upper"][:11])
    assert not np.array_equal(base["lower"][11:], changed["lower"][11:])


def test_aci_keeps_calibration_scores_fixed_while_alpha_moves():
    rng = np.random.default_rng(5)
    state = AdaptiveConformalPredictor(rng.normal(size=60), 0.1, alpha=0.1, gamma=0.05)
    scores_before = state._scores.copy()
    for actual in rng.normal(scale=3.0, size=40):
        state.predict(0.0)
        state.update(actual)
    np.testing.assert_array_equal(state._scores, scores_before)
    assert state.n_cal == 60 and state.alpha_t != 0.1


def test_split_conformal_rank_boundary_is_not_clipped():
    assert conformal_rank(9, 0.1) == 9 and conformal_rank(8, 0.1) == 9
    assert np.isinf(conformal_radius(np.arange(8.0), 0.1)) and np.isfinite(conformal_radius(np.arange(9.0), 0.1))
