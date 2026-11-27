"""Time-series input validation and chronological evaluation splits."""

import numpy as np
import pandas as pd


def load_series(source, timestamp_col, target_col, frequency=None):
    """Load a univariate CSV, sort it, and interpolate interior missing rows.

    The CSV must contain a parseable timestamp column and a numeric target.
    A regular frequency is inferred when possible; otherwise pass ``frequency``.
    """
    frame = pd.read_csv(source)
    missing_columns = [name for name in (timestamp_col, target_col) if name not in frame.columns]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}.")
    if timestamp_col == target_col:
        raise ValueError("Timestamp and target columns must be different.")
    if frame.empty:
        raise ValueError("CSV contains no observations.")

    timestamps = pd.to_datetime(frame[timestamp_col], errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"{timestamp_col} contains missing or invalid timestamps.")
    values = pd.to_numeric(frame[target_col], errors="coerce")
    if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"{target_col} must not contain infinite values.")

    series = pd.Series(values.to_numpy(dtype=float, na_value=np.nan), index=timestamps)
    series = series.sort_index()
    if series.index.has_duplicates:
        raise ValueError("Timestamps must be unique.")
    if len(series) < 3:
        raise ValueError("At least three observations are required to infer or validate frequency.")

    inferred = pd.infer_freq(series.index) if frequency is None else frequency
    if inferred is None:
        raise ValueError("Sampling frequency could not be inferred; provide frequency explicitly.")
    expected = pd.date_range(series.index[0], series.index[-1], freq=inferred)
    if not series.index.isin(expected).all():
        raise ValueError("Timestamps do not align with the requested regular frequency.")
    series = series.reindex(expected)
    series = series.interpolate(method="time", limit_area="inside")
    if series.isna().any():
        raise ValueError("Target values contain missing observations that cannot be interpolated.")
    series.index.name = timestamp_col
    series.name = target_col
    return series


def walk_forward_splits(n, train_size, cal_size, test_size, step):
    """Yield fixed-size train/calibration/test index arrays without overlap."""
    sizes = {
        "n": n,
        "train_size": train_size,
        "cal_size": cal_size,
        "test_size": test_size,
        "step": step,
    }
    if any(not isinstance(value, int) for value in sizes.values()):
        raise ValueError("n and split sizes must be integers.")
    if n < 1 or train_size < 1 or cal_size < 1 or test_size < 1 or step < 1:
        raise ValueError("n and all split sizes must be positive.")
    total = train_size + cal_size + test_size
    if total > n:
        raise ValueError("train_size + cal_size + test_size cannot exceed n.")

    for start in range(0, n - total + 1, step):
        train_end = start + train_size
        cal_end = train_end + cal_size
        yield (
            np.arange(start, train_end),
            np.arange(train_end, cal_end),
            np.arange(cal_end, cal_end + test_size),
        )
