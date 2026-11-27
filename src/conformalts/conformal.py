"""Prediction intervals used by the ConformalTS experiments."""

from collections import deque

import numpy as np


def _vector(values, name):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")


def _quantile(scores, alpha):
    """Finite-sample conformal order statistic with the (n+1) correction."""
    values = np.sort(_vector(scores, "scores"))
    rank = int(np.ceil((values.size + 1) * (1 - alpha)))
    return float(values[min(max(rank, 1), values.size) - 1])


def split_conformal(cal_residuals, y_pred, alpha):
    """Return symmetric split-conformal bounds for one or more predictions."""
    _validate_alpha(alpha)
    residuals = _vector(cal_residuals, "cal_residuals")
    predictions = np.asarray(y_pred, dtype=float)
    if not np.all(np.isfinite(predictions)):
        raise ValueError("y_pred must contain only finite values.")
    radius = _quantile(np.abs(residuals), alpha)
    return predictions - radius, predictions + radius


def gaussian_interval(cal_residuals, y_pred, alpha):
    """Return Gaussian residual bounds using the calibration bias and sample SD."""
    _validate_alpha(alpha)
    residuals = _vector(cal_residuals, "cal_residuals")
    if residuals.size < 2:
        raise ValueError("At least two calibration residuals are required.")
    predictions = np.asarray(y_pred, dtype=float)
    if not np.all(np.isfinite(predictions)):
        raise ValueError("y_pred must contain only finite values.")

    from statistics import NormalDist

    z_value = NormalDist().inv_cdf(1 - alpha / 2)
    center = predictions + np.mean(residuals)
    radius = z_value * np.std(residuals, ddof=1)
    return center - radius, center + radius


class AdaptiveConformalPredictor:
    """Online ACI state for one-step forecasts with a rolling score window."""

    def __init__(self, cal_residuals, alpha, gamma, window):
        _validate_alpha(alpha)
        residuals = _vector(cal_residuals, "cal_residuals")
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be a finite positive number.")
        if not isinstance(window, int) or window < 1:
            raise ValueError("window must be a positive integer.")
        if residuals.size < window:
            raise ValueError("cal_residuals must contain at least window values.")
        self.alpha = float(alpha)
        self.alpha_t = float(alpha)
        self.gamma = float(gamma)
        self.window = window
        self.residuals = deque(np.abs(residuals[-window:]), maxlen=window)

    def predict(self, y_pred):
        """Construct an interval before observing the next target value."""
        prediction = np.asarray(y_pred, dtype=float)
        if not np.all(np.isfinite(prediction)):
            raise ValueError("y_pred must contain only finite values.")
        radius = _quantile(np.fromiter(self.residuals, dtype=float), self.alpha_t)
        return prediction - radius, prediction + radius

    def update(self, y, y_pred, lower, upper):
        """Update ACI after the outcome is observed; return whether it was covered."""
        actual = np.asarray(y, dtype=float)
        prediction = np.asarray(y_pred, dtype=float)
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        if not all(np.all(np.isfinite(value)) for value in (actual, prediction, lower, upper)):
            raise ValueError("Observed values and interval bounds must be finite.")
        if actual.shape != prediction.shape or actual.shape != lower.shape or actual.shape != upper.shape:
            raise ValueError("y, y_pred, lower, and upper must have identical shapes.")
        if np.any(lower > upper):
            raise ValueError("lower bounds cannot exceed upper bounds.")
        covered = (lower <= actual) & (actual <= upper)
        error = float(not np.all(covered))
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - error), 0, 1))
        score = np.abs(actual - prediction)
        if score.ndim == 0:
            self.residuals.append(float(score))
        else:
            self.residuals.extend(score.tolist())
        return bool(np.all(covered))


def aci(y, y_pred, alpha, gamma, window):
    """Return chronological ACI bounds; the first ``window`` rows are warm-up NaNs.

    At each step, the interval uses only earlier absolute forecast errors. The
    observed outcome updates the miscoverage level and rolling score window.
    """
    _validate_alpha(alpha)
    actual = _vector(y, "y")
    predictions = _vector(y_pred, "y_pred")
    if actual.shape != predictions.shape:
        raise ValueError("y and y_pred must have identical shapes.")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a finite positive number.")
    if not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer.")

    lower = np.full(actual.shape, np.nan)
    upper = np.full(actual.shape, np.nan)
    if actual.size <= window:
        return lower, upper

    state = AdaptiveConformalPredictor(
        actual[:window] - predictions[:window], alpha, gamma, window
    )
    for index in range(window, actual.size):
        lo, hi = state.predict(predictions[index])
        lower[index] = float(lo)
        upper[index] = float(hi)
        state.update(actual[index], predictions[index], lo, hi)
    return lower, upper
