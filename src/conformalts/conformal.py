"""Gaussian, split-conformal and (bounded) adaptive-conformal prediction intervals.

Bias is estimated on an earlier, separate chronological block and then frozen:

    b = mean(e_bias),   score_i = |e_cal,i - b|,   centre = yhat + b.

The calibration block is not used to estimate b. This removes the dependence
introduced by re-centering calibration scores with their own sample mean. The
usual split-conformal guarantee still requires exchangeability of calibration and
future scores conditional on the fitted model and frozen bias; temporal
dependence and distribution shift can break that assumption. ACI here is a
bounded practical implementation; no guarantee is claimed for the clipping.
"""

import math
from statistics import NormalDist

import numpy as np


def _vector(values, name, min_size=1):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < min_size:
        raise ValueError(f"{name} must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1.")


def _finite_predictions(y_pred):
    predictions = np.asarray(y_pred, dtype=float)
    if not np.all(np.isfinite(predictions)):
        raise ValueError("y_pred must contain only finite values.")
    return predictions


def estimate_bias(bias_residuals):
    """Estimate forecast bias on a dedicated block that precedes calibration."""
    residuals = _vector(bias_residuals, "bias_residuals")
    return float(np.mean(residuals))


def calibration_stats(cal_residuals, bias):
    """Return (fixed_bias, scores) without estimating anything from calibration data."""
    residuals = _vector(cal_residuals, "cal_residuals")
    fixed_bias = float(bias)
    if not np.isfinite(fixed_bias):
        raise ValueError("bias must be a finite scalar estimated outside the calibration block.")
    return fixed_bias, np.abs(residuals - fixed_bias)


def conformal_rank(n_cal, alpha):
    """Finite-sample rank ceil((n + 1)(1 - alpha)); may exceed n."""
    _validate_alpha(alpha)
    if n_cal < 1:
        raise ValueError("n_cal must be a positive integer.")
    return int(math.ceil(round((n_cal + 1) * (1 - alpha), 9)))


def conformal_radius(scores, alpha, assume_sorted=False):
    """Order-statistic radius. Returns +inf when the rank exceeds the sample size."""
    values = _vector(scores, "scores")
    if not assume_sorted:
        values = np.sort(values)
    rank = conformal_rank(values.size, alpha)
    if rank > values.size:
        return float("inf")
    return float(values[rank - 1])


def gaussian_interval(cal_residuals, bias, y_pred, alpha):
    """Gaussian residual interval using a bias fixed before calibration.

    Assumes approximately normal, stable residuals. It is a baseline, not a
    distribution-free guarantee. The calibration residuals estimate scale only.
    """
    _validate_alpha(alpha)
    residuals = _vector(cal_residuals, "cal_residuals", min_size=2)
    predictions = _finite_predictions(y_pred)
    fixed_bias, _ = calibration_stats(residuals, bias)
    sigma = float(np.std(residuals - fixed_bias, ddof=1))
    radius = NormalDist().inv_cdf(1 - alpha / 2) * sigma
    centre = predictions + fixed_bias
    return centre - radius, centre + radius


def split_conformal(cal_residuals, bias, y_pred, alpha):
    """Split-conformal interval using a bias fixed on a separate earlier block.

    The radius is +inf (bounds -inf, +inf) if ceil((n+1)(1-alpha)) > n.
    Conditional exchangeability still needs to hold for the calibration and
    future scores, given the fitted forecaster and frozen bias estimate.
    """
    _validate_alpha(alpha)
    predictions = _finite_predictions(y_pred)
    fixed_bias, scores = calibration_stats(cal_residuals, bias)
    radius = conformal_radius(scores, alpha)
    centre = predictions + fixed_bias
    return centre - radius, centre + radius


class AdaptiveConformalPredictor:
    """Bounded adaptive conformal inference for one-step forecasts.

    The calibration scores are fixed. Only the miscoverage level alpha_t moves:

        alpha_{t+1} = alpha_t + gamma * (alpha_target - miss_t),

    then is projected onto [1/(n_cal+1), n_cal/(n_cal+1)] so the order statistic
    always has a valid rank. ``predict`` must be called before ``update``; the
    observed value can only influence later intervals.
    """

    def __init__(self, cal_residuals, bias, alpha, gamma):
        _validate_alpha(alpha)
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be a finite positive number.")
        self.bias, scores = calibration_stats(cal_residuals, bias)
        self._scores = np.sort(scores)
        self.n_cal = int(self._scores.size)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.alpha_min = 1.0 / (self.n_cal + 1)
        self.alpha_max = self.n_cal / (self.n_cal + 1)
        self.alpha_t = float(np.clip(alpha, self.alpha_min, self.alpha_max))
        self.n_updates = 0
        self.boundary_hits = 0
        self._pending = None

    @property
    def boundary_rate(self):
        return self.boundary_hits / self.n_updates if self.n_updates else 0.0

    def predict(self, y_pred):
        """Interval for the next target, built before that target is observed."""
        if self._pending is not None:
            raise RuntimeError("update() must be called with the observed value before the next predict().")
        prediction = float(_finite_predictions(y_pred))
        radius = conformal_radius(self._scores, self.alpha_t, assume_sorted=True)
        centre = prediction + self.bias
        lower, upper = centre - radius, centre + radius
        self._pending = (lower, upper)
        return lower, upper

    def update(self, y):
        """Reveal the observed target for the pending interval; return coverage."""
        if self._pending is None:
            raise RuntimeError("predict() must be called before update().")
        actual = float(y)
        if not np.isfinite(actual):
            raise ValueError("The observed value must be finite.")
        lower, upper = self._pending
        self._pending = None
        covered = lower <= actual <= upper
        miss = 0.0 if covered else 1.0
        proposed = self.alpha_t + self.gamma * (self.alpha - miss)
        if proposed <= self.alpha_min or proposed >= self.alpha_max:
            self.boundary_hits += 1
        self.alpha_t = float(np.clip(proposed, self.alpha_min, self.alpha_max))
        self.n_updates += 1
        return bool(covered)


def aci_stream(cal_residuals, bias, y_pred, y_obs, alpha, gamma):
    """Run ACI sequentially over a test stream.

    Interval t uses y_pred[t] and the state after observing y_obs[:t] only.
    Returns a dict with lower, upper, alpha_path (alpha_t used at each step)
    and the boundary-hit rate.
    """
    predictions = _vector(y_pred, "y_pred")
    observed = _vector(y_obs, "y_obs")
    if predictions.shape != observed.shape:
        raise ValueError("y_pred and y_obs must have identical shapes.")
    state = AdaptiveConformalPredictor(cal_residuals, bias, alpha, gamma)
    lower = np.empty(predictions.size)
    upper = np.empty(predictions.size)
    alpha_path = np.empty(predictions.size)
    for index in range(predictions.size):
        alpha_path[index] = state.alpha_t
        lower[index], upper[index] = state.predict(predictions[index])
        state.update(observed[index])
    return {"lower": lower, "upper": upper, "alpha_path": alpha_path,
            "boundary_rate": state.boundary_rate}
