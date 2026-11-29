"""Upload workflow: historical replay, then a one-step-ahead forecast with three intervals.

Lag selection for uploaded series (``default_lags``) follows the sampling cadence and the
training history that is actually available; the benchmark datasets keep their pre-declared
lags in ``config.py``.
"""

import io
import math

import numpy as np
import pandas as pd
from pandas.tseries import offsets
from pandas.tseries.frequencies import to_offset

from . import config
from .conformal import AdaptiveConformalPredictor, estimate_bias, gaussian_interval, split_conformal
from .data import chronological_split
from .models import fit_forecaster, forecast_stream, predict_next

MIN_CSV_OBS = 200         # minimum history for train / bias / calibration / replay
MIN_CAL_OBS = 20          # minimum calibration block
MIN_TRAIN_ROWS = 30       # supervised rows that must remain after the largest lag
MIN_CYCLES = 3            # a lag L is used only if the training block holds at least 3 * L observations
_DAY = 86400.0


def frequency_seconds(freq):
    """Approximate length of one sampling step in seconds, from a pandas frequency or offset.

    Fixed frequencies (seconds to weeks) are exact; months, quarters and years use mean
    calendar lengths. Raises ValueError for invalid or unsupported frequencies.
    """
    if freq is None:
        raise ValueError("The sampling frequency is unknown; pass frequency explicitly (for example 'h' or 'D').")
    try:
        offset = to_offset(freq)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid sampling frequency {freq!r}: {error}") from error
    if offset is None:
        raise ValueError(f"Invalid sampling frequency {freq!r}.")
    try:
        seconds = offset.nanos / 1e9
    except ValueError:  # calendar-based offsets have no fixed length
        n = offset.n
        if isinstance(offset, offsets.Week):
            seconds = n * 7 * _DAY
        elif isinstance(offset, (offsets.MonthBegin, offsets.MonthEnd)):
            seconds = n * 30.4375 * _DAY
        elif isinstance(offset, (offsets.QuarterBegin, offsets.QuarterEnd)):
            seconds = n * 91.3125 * _DAY
        elif isinstance(offset, (offsets.YearBegin, offsets.YearEnd)):
            seconds = n * 365.25 * _DAY
        else:
            raise ValueError(f"Unsupported sampling frequency {freq!r}: use a fixed frequency (such as 'h', "
                             "'10min', 'D', 'W') or a month, quarter or year frequency, or pass lags explicitly.")
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid sampling frequency {freq!r}: the step must be positive.")
    return float(seconds)


def _whole(x, tol=1e-6):
    return abs(x - round(x)) <= tol * max(1.0, abs(x))


def candidate_lags(step_seconds):
    """Past-only lag candidates for a series sampled every ``step_seconds`` (before history limits).

    * always 1, 2, 3 (recent dynamics);
    * sub-daily data whose step divides a day evenly: a quarter day and half a day (if the day has at
      least 8 steps), one day, two days and one week;
    * data sampled at a day or slower: weekly multiples (1, 2 and 4 weeks, when the step divides a
      week and a week has at least 2 steps) and the annual period (if it is within 2% of a whole number
      of steps and at least 4 steps).
    Sub-daily data whose step does not divide a day get only the short lags, because a daily lag would
    not fall on the sampling grid. ``default_lags`` then removes lags the history cannot support.
    """
    if not isinstance(step_seconds, (int, float, np.integer, np.floating)) or not math.isfinite(step_seconds) \
            or step_seconds <= 0:
        raise ValueError("The sampling step must be a positive, finite number of seconds.")
    step = float(step_seconds)
    found = {1, 2, 3}
    per_day = _DAY / step
    if step < _DAY:
        if _whole(per_day):
            day = int(round(per_day))
            if day >= 8:
                found.update({day // 4, day // 2})
            if day >= 2:
                found.update({day, 2 * day, 7 * day})
    else:
        per_week = 7 * _DAY / step
        if _whole(per_week) and per_week >= 2:
            week = int(round(per_week))
            found.update({week, 2 * week, 4 * week})
        per_year = 365.25 * _DAY / step
        year = int(round(per_year))
        if year >= 4 and abs(per_year - year) / per_year <= 0.02:
            found.add(year)
    return tuple(sorted(found))


def _check_explicit_lags(lags, n_train):
    try:
        raw_values = tuple(lags)  # materialise generators once; validation must not consume them twice
    except TypeError as error:
        raise ValueError("lags must be an iterable of positive integers.") from error
    if not raw_values or any(isinstance(lag, (bool, np.bool_)) or
                             not isinstance(lag, (int, np.integer)) or int(lag) < 1
                             for lag in raw_values):
        raise ValueError("lags must be a non-empty collection of positive integers.")
    values = [int(lag) for lag in raw_values]
    if len(set(values)) != len(values):
        raise ValueError(f"lags must not contain duplicates: {sorted(values)}.")
    if n_train - max(values) < MIN_TRAIN_ROWS:
        raise ValueError(f"Insufficient history for lag {max(values)}: the training block has {n_train} observations "
                         f"and at least {MIN_TRAIN_ROWS} rows must remain after the largest lag. "
                         "Choose smaller lags or provide more history.")
    return tuple(sorted(values))


def default_lags(step_seconds, n_train, lags=None):
    """Lag set for an uploaded series, limited by the available training history.

    ``step_seconds`` is the sampling step (see ``frequency_seconds``). Rule: take ``candidate_lags`` and
    keep a lag L only if ``L * MIN_CYCLES <= n_train`` (at least three cycles of that lag in the
    training block) and at least ``MIN_TRAIN_ROWS`` supervised rows remain. Short histories therefore
    fall back automatically from seasonal lags to ``(1, 2, 3)`` and, at the very least, ``(1,)``.
    Fewer than ``MIN_TRAIN_ROWS + 1`` training observations is an error. Passing ``lags`` overrides the
    rule (validated: positive integers, no duplicates, enough history).
    """
    n_train = int(n_train)
    if lags is not None:
        return _check_explicit_lags(lags, n_train)
    chosen = tuple(lag for lag in candidate_lags(step_seconds)
                   if lag * MIN_CYCLES <= n_train and n_train - lag >= MIN_TRAIN_ROWS)
    if not chosen:
        raise ValueError(f"Insufficient history: the training block has {n_train} observations, but at least "
                         f"{MIN_TRAIN_ROWS + 1} are needed to fit a model with lag 1. Provide a longer series.")
    return chosen


def select_single_upload(uploaded):
    """Return ``(name, bytes)`` from an upload mapping ``{file name: content}``; exactly one CSV is required."""
    if not uploaded:
        raise ValueError("No file was uploaded. Upload exactly one CSV file.")
    if len(uploaded) != 1:
        names = ", ".join(sorted(str(name) for name in uploaded))
        raise ValueError(f"{len(uploaded)} files were uploaded ({names}). Upload exactly one CSV file; "
                         "the notebook never picks one for you.")
    name, content = next(iter(uploaded.items()))
    if not str(name).lower().endswith(".csv"):
        raise ValueError(f"{name!r} is not a .csv file.")
    return name, content


def csv_columns(content):
    """Column names of an uploaded CSV (bytes), so the user can choose the timestamp and target columns."""
    return [str(column) for column in pd.read_csv(io.BytesIO(content), nrows=5).columns]


def run_csv_workflow(series, alpha=config.ALPHA, gamma=config.GAMMA_PRIMARY, train_frac=0.6,
                     bias_frac=0.1, cal_frac=0.15, lags=None):
    """Replay the history, then forecast the next observation.

    ``series`` must come from ``load_series`` (regular index with a frequency).
    Returns a dict with the replay table, the next-step table, and coverage on the replay.
    ACI only ever sees outcomes that were already revealed in the replay. ``lags`` overrides the
    automatic, frequency-aware lag selection.
    """
    if series.index.freq is None:
        raise ValueError("series needs a regular index with a frequency; load it with load_series.")
    if len(series) < MIN_CSV_OBS:
        raise ValueError(f"At least {MIN_CSV_OBS} observations are required so the history can be split into "
                         f"training, bias-estimation, calibration and replay blocks; found {len(series)}.")
    values = series.to_numpy(dtype=float)
    train, bias_range, cal, replay = chronological_split(len(values), train_frac, bias_frac, cal_frac)
    if bias_range[1] - bias_range[0] < 2:
        raise ValueError("The bias-estimation block must contain at least 2 observations. Provide more history.")
    if cal[1] - cal[0] < MIN_CAL_OBS:
        raise ValueError(f"The calibration block has {cal[1] - cal[0]} observations; at least {MIN_CAL_OBS} "
                         "are required. Provide more history.")
    n_train = train[1] - train[0]
    if lags is None:
        step_seconds = frequency_seconds(series.index.freq)  # raises a clear error for unsupported frequencies
        lags = default_lags(step_seconds, n_train)
        dropped = tuple(lag for lag in candidate_lags(step_seconds) if lag not in lags)
    else:
        lags, dropped = default_lags(None, n_train, lags), ()
    model, _ = fit_forecaster(values[train[0]:train[1]], lags)

    bias_idx = np.arange(*bias_range)
    cal_idx = np.arange(*cal)
    replay_idx = np.arange(*replay)
    bias_pred = forecast_stream(model, values, bias_idx, lags)
    bias_residuals = values[bias_idx] - bias_pred
    bias = estimate_bias(bias_residuals)
    cal_pred = forecast_stream(model, values, cal_idx, lags)
    residuals = values[cal_idx] - cal_pred
    replay_pred = forecast_stream(model, values, replay_idx, lags)
    g_lo, g_hi = gaussian_interval(residuals, bias, replay_pred, alpha)
    s_lo, s_hi = split_conformal(residuals, bias, replay_pred, alpha)

    state = AdaptiveConformalPredictor(residuals, bias, alpha, gamma)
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
    ng_lo, ng_hi = gaussian_interval(residuals, bias, next_pred, alpha)
    ns_lo, ns_hi = split_conformal(residuals, bias, next_pred, alpha)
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
            "dropped_lags": dropped, "aci_boundary_rate": state.boundary_rate, "bias": bias,
            "bias_range": bias_range, "calibration_range": cal}
