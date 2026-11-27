"""Evaluation metrics for point forecasts and prediction intervals."""

import numpy as np


def _paired_arrays(y, lo, hi=None):
    actual = np.asarray(y, dtype=float)
    lower = np.asarray(lo, dtype=float)
    upper = None if hi is None else np.asarray(hi, dtype=float)
    arrays = (actual, lower) if upper is None else (actual, lower, upper)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Inputs must be one-dimensional arrays.")
    if any(array.shape != actual.shape for array in arrays):
        raise ValueError("Inputs must have identical shapes.")
    if actual.size == 0:
        raise ValueError("Inputs must not be empty.")
    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise ValueError("Inputs must contain only finite values.")
    if upper is not None and np.any(lower > upper):
        raise ValueError("Lower interval bounds cannot exceed upper bounds.")
    return actual, lower, upper


def coverage(y, lo, hi):
    """Fraction of observations inside their prediction intervals."""
    actual, lower, upper = _paired_arrays(y, lo, hi)
    return float(np.mean((lower <= actual) & (actual <= upper)))


def mean_width(lo, hi):
    """Average prediction-interval width."""
    lower = np.asarray(lo, dtype=float)
    upper = np.asarray(hi, dtype=float)
    if lower.ndim != 1 or upper.ndim != 1 or lower.shape != upper.shape:
        raise ValueError("lo and hi must be one-dimensional arrays of identical shape.")
    if lower.size == 0 or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
        raise ValueError("lo and hi must be non-empty and contain only finite values.")
    if np.any(lower > upper):
        raise ValueError("Lower interval bounds cannot exceed upper bounds.")
    return float(np.mean(upper - lower))


def interval_score(y, lo, hi, alpha):
    """Compute the Winkler interval score; lower values are better."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")
    actual, lower, upper = _paired_arrays(y, lo, hi)
    below = np.maximum(lower - actual, 0)
    above = np.maximum(actual - upper, 0)
    return float(np.mean((upper - lower) + (2 / alpha) * (below + above)))


def pinball_loss(y, q_pred, tau):
    """Mean quantile (pinball) loss at quantile level tau."""
    actual = np.asarray(y, dtype=float)
    prediction = np.asarray(q_pred, dtype=float)
    if actual.ndim != 1 or prediction.shape != actual.shape or actual.size == 0:
        raise ValueError("y and q_pred must be non-empty one-dimensional arrays of equal size.")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(prediction)):
        raise ValueError("y and q_pred must contain only finite values.")
    if not 0 < tau < 1:
        raise ValueError("tau must be strictly between 0 and 1.")
    error = actual - prediction
    return float(np.mean(np.maximum(tau * error, (tau - 1) * error)))


def rolling_coverage(y, lo, hi, window=200):
    """Return trailing-window coverage, with NaN for the initial warm-up rows."""
    actual, lower, upper = _paired_arrays(y, lo, hi)
    if not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer.")
    result = np.full(actual.shape, np.nan)
    if window > actual.size:
        return result
    covered = ((lower <= actual) & (actual <= upper)).astype(float)
    cumulative = np.concatenate(([0.0], np.cumsum(covered)))
    result[window - 1 :] = (
        cumulative[window:] - cumulative[:-window]
    ) / window
    return result
