"""Shared forecasting pipeline and the experiment grid.

Every interval method sees the same LightGBM forecasts, the same chronological
calibration block and the same test timestamps. Shifts are applied to the held-out
stream only, after the shift parameters are fixed from training data.
"""

import numpy as np
import pandas as pd

from . import config, metrics
from .conformal import aci_stream, estimate_bias, gaussian_interval, split_conformal
from .data import rolling_origins
from .models import fit_forecaster, forecast_stream, seasonal_naive_forecast

SCENARIOS = (("natural", 0.0),) + tuple(("level", m) for m in config.LEVEL_SHIFTS) \
    + tuple(("scale", m) for m in config.SCALE_SHIFTS)


def apply_shift(values, start, stop, change_point, kind, magnitude, train_mean, train_std):
    """Return a copy of ``values`` with a shift on [change_point, stop) of the test stream.

    level: add magnitude * train_std.  scale: train_mean + magnitude * (y - train_mean).
    ``train_mean`` and ``train_std`` must come from the training segment only.
    """
    shifted = np.array(values, dtype=float, copy=True)
    if kind == "natural":
        return shifted
    if not start <= change_point < stop:
        raise ValueError("change_point must lie inside the test stream.")
    if kind == "level":
        shifted[change_point:stop] += magnitude * train_std
    elif kind == "scale":
        shifted[change_point:stop] = train_mean + magnitude * (shifted[change_point:stop] - train_mean)
    else:
        raise ValueError("kind must be natural, level or scale.")
    return shifted


def interval_streams(values, model, lags, bias_range, cal_range, test_range, alpha=config.ALPHA,
                     gammas=None):
    """Build intervals using separate bias-estimation and untouched calibration blocks.

    ``values`` is the observed series (already shifted, if a shift is simulated).
    The forecast model is fixed before both blocks. Bias is estimated only on
    ``bias_range`` and frozen before conformity scores are calculated on
    ``cal_range``. Test forecasts use past values only; ACI updates after outcomes.
    """
    selected_gammas = ((config.GAMMA_PRIMARY,) + config.GAMMA_SENSITIVITY) if gammas is None else tuple(gammas)
    bias_idx = np.arange(*bias_range)
    cal_idx = np.arange(*cal_range)
    test_idx = np.arange(*test_range)
    bias_pred = forecast_stream(model, values, bias_idx, lags)
    bias_residuals = values[bias_idx] - bias_pred
    bias = estimate_bias(bias_residuals)
    cal_pred = forecast_stream(model, values, cal_idx, lags)
    residuals = values[cal_idx] - cal_pred
    test_pred = forecast_stream(model, values, test_idx, lags)
    y_test = values[test_idx]
    out = {"test_idx": test_idx, "y": y_test, "yhat": test_pred, "intervals": {}, "alpha_paths": {},
           "boundary_rate": {}}
    out["intervals"]["gaussian"] = gaussian_interval(residuals, bias, test_pred, alpha)
    out["intervals"]["split_conformal"] = split_conformal(residuals, bias, test_pred, alpha)
    for gamma in selected_gammas:
        result = aci_stream(residuals, bias, test_pred, y_test, alpha, gamma)
        name = f"aci_gamma_{gamma}"
        out["intervals"][name] = (result["lower"], result["upper"])
        out["alpha_paths"][name] = result["alpha_path"]
        out["boundary_rate"][name] = result["boundary_rate"]
    out["bias_residuals"] = bias_residuals
    out["cal_residuals"] = residuals
    out["bias"] = bias
    return out


def select_n_estimators(values, origin, spec):
    """Choose n_estimators on validation RMSE only; return (model, table)."""
    train = values[slice(*origin["train"])]
    val_idx = np.arange(*origin["val"])
    best, rows = None, []
    for n_est in config.N_ESTIMATORS_GRID:
        model, _ = fit_forecaster(train, spec.lags, n_estimators=n_est)
        val_rmse = metrics.rmse(values[val_idx], forecast_stream(model, values, val_idx, spec.lags))
        rows.append({"n_estimators": n_est, "val_rmse": val_rmse})
        if best is None or val_rmse < best[0]:
            best = (val_rmse, model, n_est)
    return best[1], best[2], pd.DataFrame(rows)


def _interval_row(streams, name, change_point, window, alpha, kind):
    lo, hi = streams["intervals"][name]
    y = streams["y"]
    pre_cov, post_cov = metrics.pre_post_coverage(y, lo, hi, change_point)
    pre_w, post_w = metrics.pre_post_width(lo, hi, change_point)
    recovery = metrics.recovery_time(y, lo, hi, change_point, window, config.RECOVERY_BAND) \
        if kind != "natural" else None
    return {
        "coverage": metrics.coverage(y, lo, hi),
        "mean_width": metrics.mean_width(lo, hi),
        "interval_score": metrics.interval_score(y, lo, hi, alpha),
        "pre_coverage": pre_cov, "post_coverage": post_cov,
        "pre_width": pre_w, "post_width": post_w,
        "width_inflation": post_w / pre_w,
        "post_coverage_deficit": (1 - alpha) - post_cov,
        "excess_misses": metrics.cumulative_excess_misses(y, lo, hi, change_point, alpha),
        "recovered": None if kind == "natural" else recovery is not None,
        "recovery_time": np.nan if recovery is None else float(recovery),
        "boundary_rate": streams["boundary_rate"].get(name, np.nan),
    }


def run_dataset(values, spec, n_origins=config.N_ORIGINS, alpha=config.ALPHA, keep_streams=True,
                scenarios=None, gammas=None):
    """Run selected scenarios on all rolling origins.

    Returns (interval_df, point_df, selection_df, streams). One row per
    origin x scenario x method; per-origin results are never aggregated away.
    ``scenarios`` and ``gammas`` default to the complete research grid. Pass
    ``scenarios=(("natural", 0.0),)`` and ``gammas=()`` for the Week 2
    baseline.
    """
    selected_scenarios = SCENARIOS if scenarios is None else tuple(scenarios)
    selected_gammas = ((config.GAMMA_PRIMARY,) + config.GAMMA_SENSITIVITY) if gammas is None else tuple(gammas)
    values = np.asarray(values, dtype=float)
    origins = rolling_origins(values.size, spec.train_size, spec.val_size, spec.cal_size,
                              spec.test_size, n_origins)
    interval_rows, point_rows, selection_rows, streams = [], [], [], {}
    for origin in origins:
        train = values[slice(*origin["train"])]
        train_mean, train_std = float(train.mean()), float(train.std(ddof=1))
        model, n_est, table = select_n_estimators(values, origin, spec)
        table = table.assign(dataset=spec.key, origin=origin["origin"], selected=table["n_estimators"] == n_est)
        selection_rows.append(table)
        test_start, test_stop = origin["test"]
        change_point = int(config.CHANGE_POINT_FRACTION * (test_stop - test_start))
        for kind, magnitude in selected_scenarios:
            observed = apply_shift(values, test_start, test_stop, test_start + change_point, kind,
                                   magnitude, train_mean, train_std)
            streams_ = interval_streams(observed, model, spec.lags, origin["bias"], origin["cal"],
                                        origin["test"], alpha, gammas=selected_gammas)
            base = {"dataset": spec.key, "origin": origin["origin"], "scenario": kind,
                    "magnitude": magnitude, "change_point": change_point}
            for name in streams_["intervals"]:
                row = {**base, "method": name, "is_sensitivity": name.startswith("aci_gamma_")
                       and name != f"aci_gamma_{config.GAMMA_PRIMARY}"}
                row.update(_interval_row(streams_, name, change_point, spec.window, alpha, kind))
                interval_rows.append(row)
            y = streams_["y"]
            test_idx = streams_["test_idx"]
            sn = seasonal_naive_forecast(observed, test_idx, spec.seasonal_period)
            point_rows.append({**base, "forecaster": "seasonal_naive", "mae": metrics.mae(y, sn),
                               "rmse": metrics.rmse(y, sn)})
            point_rows.append({**base, "forecaster": "lightgbm", "mae": metrics.mae(y, streams_["yhat"]),
                               "rmse": metrics.rmse(y, streams_["yhat"])})
            if keep_streams:
                streams[(origin["origin"], kind, magnitude)] = streams_
    return (pd.DataFrame(interval_rows), pd.DataFrame(point_rows),
            pd.concat(selection_rows, ignore_index=True), streams)


def summarize(interval_df):
    """Mean and standard deviation across rolling origins, per dataset, scenario and method."""
    keys = ["dataset", "scenario", "magnitude", "method"]
    numeric = ["coverage", "mean_width", "interval_score", "pre_coverage", "post_coverage",
               "pre_width", "post_width", "width_inflation", "post_coverage_deficit",
               "excess_misses", "boundary_rate"]
    grouped = interval_df.groupby(keys, sort=False)
    summary = grouped[numeric].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    extra = grouped.agg(n_origins=("origin", "nunique"),
                        n_recovered=("recovered", lambda s: int(s.fillna(False).astype(bool).sum())),
                        recovery_time_mean=("recovery_time", "mean"))
    return summary.join(extra).reset_index()
