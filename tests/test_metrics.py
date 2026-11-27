import numpy as np
from conformalts import metrics as m

def test_coverage():
    assert m.coverage(np.array([1, 2, 3, 4]), np.array([0, 0, 0, 0]), np.array([2, 2, 2, 2])) == 0.5

def test_mean_width():
    assert m.mean_width(np.array([0, 1]), np.array([2, 4])) == 2.5

def test_pinball_median_is_half_abs_error():
    y = np.array([1.0, 3.0]); q = np.array([2.0, 2.0])
    assert abs(m.pinball_loss(y, q, 0.5) - 0.5) < 1e-9


def test_interval_score_hand_computed_example():
    assert m.interval_score(
        np.array([0.0, 3.0]),
        np.array([1.0, 1.0]),
        np.array([2.0, 2.0]),
        0.2,
    ) == 11.0


def test_rolling_coverage_uses_only_trailing_observations():
    result = m.rolling_coverage(
        np.array([0, 3, 0, 3]),
        np.array([0, 0, 0, 0]),
        np.array([1, 1, 1, 1]),
        window=2,
    )
    assert np.isnan(result[0])
    np.testing.assert_array_equal(result[1:], np.array([0.5, 0.5, 0.5]))
