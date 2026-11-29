"""Upload workflow: historical replay, then a one-step-ahead forecast with three intervals."""

import numpy as np
import pandas as pd

from . import config
from .conformal import AdaptiveConformalPredictor, calibration_stats, gaussian_interval, split_conformal
from .data import chronological_split
from .models import fit_forecaster, forecast_stream, predict_next

MIN_CSV_OBS = 200


def default_lags(frequency_seconds, n_train):
    """Frequency-aware lag set, shortened to what the training history can support."""
    if frequency_seconds <= 15 * 60:
        base = config.DATASETS["appliances"].lags
    elif frequency_seconds <= 2 * 3600:
        base = config.DATASETS["etth1"].lags
    elif frequency_seconds <= 2 * 86400:
        base = (1, 2, 3, 7, 14, 28)
    else:
        base = (1, 2, 3, 4, 6, 12)
    lags = tuple(lag for lag in base if lag <= max(1, n_train // 5))
    return lags or (1,)


def run_csv_workflow(series, alpha=config.ALPHA, gamma=config.GAMMA_PRIMARY, train_frac=0.6, cal_frac=0.2,
                     lags=None):
    """Replay the history, then forecast the next observation.

    ``series`` must come from ``load_series`` (regular index with a frequency).
    Returns a dict with the replay table, the next-step table, and coverage on the replay.
    ACI only ever sees outcomes that were already revealed in the replay.
    """
    if series.index.freq is None:
        raise ValueError("series needs a regular index with a frequency; load it with load_series.")
    if len(series) < MIN_CSV_OBS:
        raise ValueError(f"At least {MIN_CSV_OBS} observations are required; found {len(series)}.")
    values = series.to_numpy(dtype=float)
    train, cal, replay = chronological_split(len(values), train_frac, cal_frac)
    if cal[1] - cal[0] < 20:
        raise ValueError("The calibration block is too small; provide more history.")
    step = pd.Timedelta(series.index.freq) if not isinstance(series.index.freq, pd.DateOffset) \
        or hasattr(series.index.freq, "nanos") else pd.Timedelta(days=30)
    lags = tuple(lags) if lags is not None else default_lags(step.total_seconds(), train[1] - train[0])
    model, _ = fit_forecaster(values[train[0]:train[1]], lags)

    cal_idx = np.arange(*cal)
    replay_idx = np.arange(*replay)
    cal_pred = forecast_stream(model, values, cal_idx, lags)
    residuals = values[cal_idx] - cal_pred
    replay_pred = forecast_stream(model, values, replay_idx, lags)
    g_lo, g_hi = gaussian_interval(residuals, replay_pred, alpha)
    s_lo, s_hi = split_conformal(residuals, replay_pred, alpha)

    state = AdaptiveConformalPredictor(residuals, alpha, gamma)
    a_lo, a_hi, a_path = [], [], []
    for pred, actual in zip(replay_pred, values[replay_idx]):
        a_path.append(state.alpha_t)
        lo, hi = state.predict(pred)
        a_lo.append(lo)
        a_hi.append(hi)
        state.update(actual)  # outcome revealed only after the interval was issued
    replay_df = pd.DataFrame({
        "timestamp": series.index[replay_idx], "actual": values[replay_idx], "forecast": replay_pred,
        "gaussian_lower": g_lo, "gaussian_upper": g_hi,
        "split_conformal_lower": s_lo, "split_conformal_upper": s_hi,
        "aci_lower": a_lo, "aci_upper": a_hi, "aci_alpha_t": a_path,
    })

    next_pred = predict_next(model, values, lags)
    bias, _ = calibration_stats(residuals)
    ng_lo, ng_hi = gaussian_interval(residuals, next_pred, alpha)
    ns_lo, ns_hi = split_conformal(residuals, next_pred, alpha)
    na_lo, na_hi = state.predict(next_pred)  # state already holds the replay feedback
    next_df = pd.DataFrame([{
        "timestamp": series.index[-1] + series.index.freq, "forecast": next_pred,
        "bias_adjusted_forecast": next_pred + bias,
        "gaussian_lower": float(ng_lo), "gaussian_upper": float(ng_hi),
        "split_conformal_lower": float(ns_lo), "split_conformal_upper": float(ns_hi),
        "aci_lower": float(na_lo), "aci_upper": float(na_hi), "aci_alpha_t": state.alpha_t,
    }])
    covered = {m: float(((replay_df[f"{m}_lower"] <= replay_df["actual"])
                         & (replay_df["actual"] <= replay_df[f"{m}_upper"])).mean())
               for m in ("gaussian", "split_conformal", "aci")}
    return {"replay": replay_df, "next": next_df, "replay_coverage": covered, "lags": lags,
            "aci_boundary_rate": state.boundary_rate}
