import numpy as np
import pytest

from conformalts import metrics as m


def test_point_metrics():
    y, p = np.array([1.0, 2.0, 5.0]), np.array([1.0, 4.0, 2.0])
    assert m.mae(y, p) == pytest.approx(5 / 3)
    assert m.rmse(y, p) == pytest.approx(np.sqrt(13 / 3))


def test_coverage_width_and_interval_score():
    y, lo, hi = np.array([1.0, 3.0, 9.0]), np.zeros(3), np.array([2.0, 2.0, 2.0])
    assert m.coverage(y, lo, hi) == pytest.approx(1 / 3)
    assert m.mean_width(lo, hi) == 2.0
    # widths 2 each; penalties: (3-2)=1 and (9-2)=7 with factor 2/0.1
    assert m.interval_score(y, lo, hi, 0.1) == pytest.approx(2 + (2 / 0.1) * (1 + 7) / 3)


def test_infinite_bounds_are_supported():
    y = np.array([1.0, 2.0])
    lo, hi = np.full(2, -np.inf), np.full(2, np.inf)
    assert m.coverage(y, lo, hi) == 1.0
    assert m.mean_width(lo, hi) == np.inf


def test_pinball_median_is_half_abs_error():
    assert m.pinball_loss([1.0, 3.0], [2.0, 2.0], 0.5) == pytest.approx(0.5)


def test_rolling_coverage_warmup_is_nan_for_first_window_minus_one_rows():
    y = np.array([0.0, 0.0, 5.0, 0.0, 0.0])
    rc = m.rolling_coverage(y, np.full(5, -1.0), np.full(5, 1.0), window=2)
    assert np.isnan(rc[0]) and rc[1] == 1.0 and rc[2] == 0.5 and rc[3] == 0.5 and rc[4] == 1.0
    assert np.isnan(m.rolling_coverage(y[:1], [-1.0], [1.0], window=3)).all()


def _stream(misses):
    y = np.array([5.0 if miss else 0.0 for miss in misses])
    return y, np.full(len(misses), -1.0), np.full(len(misses), 1.0)


def test_pre_post_coverage_deficit_and_excess_misses():
    y, lo, hi = _stream([0] * 5 + [1] * 5)
    assert m.pre_post_coverage(y, lo, hi, 5) == (1.0, 0.0)
    assert m.post_shift_coverage_deficit(y, lo, hi, 5, 0.1) == pytest.approx(0.9)
    assert m.cumulative_excess_misses(y, lo, hi, 5, 0.1) == pytest.approx(5 * 0.9)


def test_width_inflation_ratio():
    lo = np.array([-1.0, -1.0, -2.0, -2.0])
    hi = np.array([1.0, 1.0, 2.0, 2.0])
    assert m.width_inflation_ratio(lo, hi, 2) == pytest.approx(2.0)


def test_recovery_time_departs_then_returns_to_band():
    # window 10: a run of misses after the change point drops coverage, then it climbs back to 0.9.
    misses = [0] * 20 + [1] * 6 + [0] * 30
    y, lo, hi = _stream(misses)
    t = m.recovery_time(y, lo, hi, change_point=20, window=10, band=(0.85, 0.95))
    assert isinstance(t, int) and t > 0


def test_recovery_time_none_when_it_never_returns_and_zero_when_it_never_leaves():
    y, lo, hi = _stream([0] * 8 + [1] * 12)
    assert m.recovery_time(y, lo, hi, 8, 4) is None
    y, lo, hi = _stream(([0] * 9 + [1]) * 4)  # steady 90% coverage with window 10
    assert m.recovery_time(y, lo, hi, 20, 10) == 0


def test_validation_errors():
    with pytest.raises(ValueError, match="identical"):
        m.coverage([1.0], [0.0, 0.0], [2.0, 2.0])
    with pytest.raises(ValueError, match="cannot exceed"):
        m.coverage([1.0], [2.0], [0.0])
    with pytest.raises(ValueError, match="change_point"):
        m.pre_post_coverage([1.0, 1.0], [0.0, 0.0], [2.0, 2.0], 0)
