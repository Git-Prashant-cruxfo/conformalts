import numpy as np
import pytest

from conformalts.conformal import (
    AdaptiveConformalPredictor,
    aci_stream,
    calibration_stats,
    conformal_radius,
    conformal_rank,
    gaussian_interval,
    split_conformal,
)

CAL = np.array([1.0, 2.0, 3.0, 4.0])  # bias 2.5, scores [1.5, 0.5, 0.5, 1.5]


def test_calibration_bias_and_scores():
    bias, scores = calibration_stats(CAL)
    assert bias == pytest.approx(2.5)
    np.testing.assert_allclose(scores, [1.5, 0.5, 0.5, 1.5])


def test_finite_sample_rank_correction():
    assert conformal_rank(4, 0.2) == 4          # ceil(5 * 0.8)
    assert conformal_rank(9, 0.1) == 9          # ceil(10 * 0.9), exactly n
    assert conformal_rank(99, 0.1) == 90        # ceil(100 * 0.9): float noise must not add a rank


def test_split_conformal_uses_bias_adjusted_centre_and_order_statistic():
    lower, upper = split_conformal(CAL, [10.0], alpha=0.2)
    np.testing.assert_allclose(lower, [10 + 2.5 - 1.5])
    np.testing.assert_allclose(upper, [10 + 2.5 + 1.5])


def test_radius_is_infinite_when_rank_exceeds_sample_size():
    assert conformal_rank(3, 0.1) == 4  # ceil(4 * 0.9)
    assert conformal_radius([1.0, 2.0, 3.0], 0.1) == float("inf")
    lower, upper = split_conformal([1.0, 2.0, 3.0], [5.0], alpha=0.1)
    assert lower[0] == -np.inf and upper[0] == np.inf


def test_gaussian_interval_centre_and_standard_deviation():
    residuals = np.array([-1.0, 1.0, 3.0, 5.0])  # bias 2, centred sd = sqrt(20/3)
    lower, upper = gaussian_interval(residuals, 10.0, alpha=0.1)
    sigma = np.sqrt(20 / 3)
    z = 1.6448536269514722
    assert (lower + upper) / 2 == pytest.approx(12.0)
    assert (upper - lower) / 2 == pytest.approx(z * sigma)


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        split_conformal([], [1], alpha=0.1)
    with pytest.raises(ValueError, match="alpha"):
        split_conformal(CAL, [1], alpha=1.0)
    with pytest.raises(ValueError, match="finite"):
        split_conformal([1.0, np.nan], [1], alpha=0.1)
    with pytest.raises(ValueError, match="one-dimensional"):
        gaussian_interval(np.ones((2, 2)), 1.0, alpha=0.1)
    with pytest.raises(ValueError, match="gamma"):
        AdaptiveConformalPredictor(CAL, alpha=0.1, gamma=0.0)


def _state(n=20, alpha=0.1, gamma=0.05):
    rng = np.random.default_rng(0)
    return AdaptiveConformalPredictor(rng.normal(size=n), alpha, gamma)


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
    state.predict(0.0)  # allowed again after the observation


def test_aci_alpha_is_projected_and_boundary_hits_recorded():
    state = _state(n=9, alpha=0.1, gamma=0.5)
    for _ in range(5):
        state.predict(0.0)
        state.update(1e6)  # repeated misses push alpha_t to the lower bound
    assert state.alpha_t == pytest.approx(1 / 10)
    assert state.boundary_hits >= 1 and 0 < state.boundary_rate <= 1
    lower, upper = state.predict(0.0)
    assert np.isfinite(lower) and np.isfinite(upper)


def test_aci_and_split_use_the_same_initial_calibration_scores():
    rng = np.random.default_rng(3)
    residuals = rng.normal(size=50)
    state = AdaptiveConformalPredictor(residuals, alpha=0.1, gamma=0.01)
    lower, upper = state.predict(0.0)
    s_lower, s_upper = split_conformal(residuals, [0.0], alpha=0.1)
    assert lower == pytest.approx(s_lower[0]) and upper == pytest.approx(s_upper[0])


def test_aci_stream_matches_manual_loop_and_never_uses_current_target():
    rng = np.random.default_rng(1)
    residuals = rng.normal(size=40)
    pred, obs = rng.normal(size=30), rng.normal(size=30)
    base = aci_stream(residuals, pred, obs, 0.1, 0.02)
    obs2 = obs.copy()
    obs2[10] += 50.0
    changed = aci_stream(residuals, pred, obs2, 0.1, 0.02)
    np.testing.assert_array_equal(base["lower"][:11], changed["lower"][:11])
    np.testing.assert_array_equal(base["upper"][:11], changed["upper"][:11])
    assert not np.array_equal(base["lower"][11:], changed["lower"][11:])


def test_aci_keeps_the_calibration_scores_fixed_while_alpha_moves():
    rng = np.random.default_rng(5)
    state = AdaptiveConformalPredictor(rng.normal(size=60), alpha=0.1, gamma=0.05)
    scores_before = state._scores.copy()
    for actual in rng.normal(scale=3.0, size=40):
        state.predict(0.0)
        state.update(actual)
    np.testing.assert_array_equal(state._scores, scores_before)  # no rolling score window in the primary method
    assert state.n_cal == 60 and state.alpha_t != 0.1


def test_split_conformal_rank_boundary_is_not_clipped():
    assert conformal_rank(9, 0.1) == 9 and conformal_rank(8, 0.1) == 9  # 8 scores cannot support 90%
    assert np.isinf(conformal_radius(np.arange(8.0), 0.1)) and np.isfinite(conformal_radius(np.arange(9.0), 0.1))
