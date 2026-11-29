"""Point-forecast and interval metrics. All values are empirical measurements, not guarantees."""

import numpy as np


def _series(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    return array


def _paired_arrays(y, lo, hi=None):
    """Validate paired arrays. Observations must be finite; bounds may be +/-inf but not NaN."""
    actual = _series(y, "y")
    lower = _series(lo, "lo")
    upper = None if hi is None else _series(hi, "hi")
    arrays = (actual, lower) if upper is None else (actual, lower, upper)
    if any(array.shape != actual.shape for array in arrays):
        raise ValueError("Inputs must have identical shapes.")
    if not np.all(np.isfinite(actual)):
        raise ValueError("Observed values must be finite.")
    if any(np.isnan(array).any() for array in arrays):
        raise ValueError("Inputs must not contain NaN.")
    if upper is not None and np.any(lower > upper):
        raise ValueError("Lower interval bounds cannot exceed upper bounds.")
    return actual, lower, upper


def mae(y, y_pred):
    actual, predicted = _series(y, "y"), _series(y_pred, "y_pred")
    if actual.shape != predicted.shape:
        raise ValueError("y and y_pred must have identical shapes.")
    return float(np.mean(np.abs(actual - predicted)))


def rmse(y, y_pred):
    actual, predicted = _series(y, "y"), _series(y_pred, "y_pred")
    if actual.shape != predicted.shape:
        raise ValueError("y and y_pred must have identical shapes.")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def covered_mask(y, lo, hi):
    actual, lower, upper = _paired_arrays(y, lo, hi)
    return (lower <= actual) & (actual <= upper)


def coverage(y, lo, hi):
    """Fraction of observations inside their prediction intervals."""
    return float(np.mean(covered_mask(y, lo, hi)))


def mean_width(lo, hi):
    """Average interval width (inf if any interval is unbounded)."""
    lower, upper = _series(lo, "lo"), _series(hi, "hi")
    if lower.shape != upper.shape:
        raise ValueError("lo and hi must have identical shapes.")
    if np.isnan(lower).any() or np.isnan(upper).any():
        raise ValueError("lo and hi must not contain NaN.")
    if np.any(lower > upper):
        raise ValueError("Lower interval bounds cannot exceed upper bounds.")
    return float(np.mean(upper - lower))


def interval_score(y, lo, hi, alpha):
    """Winkler interval score (lower is better)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")
    actual, lower, upper = _paired_arrays(y, lo, hi)
    below = np.maximum(lower - actual, 0)
    above = np.maximum(actual - upper, 0)
    return float(np.mean((upper - lower) + (2 / alpha) * (below + above)))


def pinball_loss(y, q_pred, tau):
    actual, prediction = _series(y, "y"), _series(q_pred, "q_pred")
    if actual.shape != prediction.shape:
        raise ValueError("y and q_pred must be non-empty arrays of equal size.")
    if not 0 < tau < 1:
        raise ValueError("tau must be strictly between 0 and 1.")
    error = actual - prediction
    return float(np.mean(np.maximum(tau * error, (tau - 1) * error)))


def rolling_coverage(y, lo, hi, window):
    """Trailing-window coverage.

    Entry t covers observations t-window+1 .. t. The first window-1 entries are NaN
    (warm-up): a full window is required before a value is reported.
    """
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer.")
    mask = covered_mask(y, lo, hi).astype(float)
    result = np.full(mask.shape, np.nan)
    if window > mask.size:
        return result
    cumulative = np.concatenate(([0.0], np.cumsum(mask)))
    result[window - 1:] = (cumulative[window:] - cumulative[:-window]) / window
    return result


def _split_at(change_point, size):
    if not 0 < change_point < size:
        raise ValueError("change_point must lie strictly inside the stream.")
    return change_point


def pre_post_coverage(y, lo, hi, change_point):
    """Return (pre-shift coverage, post-shift coverage)."""
    mask = covered_mask(y, lo, hi)
    cp = _split_at(change_point, mask.size)
    return float(np.mean(mask[:cp])), float(np.mean(mask[cp:]))


def pre_post_width(lo, hi, change_point):
    lower, upper = _series(lo, "lo"), _series(hi, "hi")
    cp = _split_at(change_point, lower.size)
    width = upper - lower
    return float(np.mean(width[:cp])), float(np.mean(width[cp:]))


def post_shift_coverage_deficit(y, lo, hi, change_point, alpha):
    """Nominal coverage minus post-shift empirical coverage (positive = under-coverage)."""
    return float((1 - alpha) - pre_post_coverage(y, lo, hi, change_point)[1])


def width_inflation_ratio(lo, hi, change_point):
    """Post-shift mean width divided by pre-shift mean width."""
    pre, post = pre_post_width(lo, hi, change_point)
    return float(post / pre)


def cumulative_excess_misses(y, lo, hi, change_point, alpha):
    """Sum over post-shift steps of (miss_t - alpha): misses above the nominal rate."""
    mask = covered_mask(y, lo, hi)
    cp = _split_at(change_point, mask.size)
    return float(np.sum((~mask[cp:]).astype(float) - alpha))


def recovery_time(y, lo, hi, change_point, window, band=(0.85, 0.95)):
    """Observations from the shift point until trailing coverage returns to ``band``.

    Defined before the experiments were run: from ``change_point`` onward, find the first
    step at which the trailing ``window``-step coverage is outside the band (the departure);
    recovery is the first later step back inside the band. Returns 0 if coverage never leaves
    the band, and None if it leaves and does not return within the stream.
    Descriptive diagnostic only; it is not a coverage guarantee.
    """
    rolling = rolling_coverage(y, lo, hi, window)
    cp = _split_at(change_point, rolling.size)
    departed = False
    for t in range(cp, rolling.size):
        value = rolling[t]
        if np.isnan(value):
            continue
        inside = band[0] <= value <= band[1]
        if not departed:
            departed = not inside
        elif inside:
            return int(t - cp)
    return None if departed else 0
