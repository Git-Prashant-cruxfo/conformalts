"""Strict time-series loading and chronological splitting.

Nothing here fabricates or silently repairs observations. Missing timestamps or
target values are errors unless the caller opts in to ``missing="ffill"``, which
carries the last *past* observation forward (it never uses a later value).
"""

import warnings

import numpy as np
import pandas as pd


class DataQualityError(ValueError):
    """Raised when a series fails validation; the message lists every problem found."""


def load_series(source, timestamp_col, target_col, frequency=None, *, missing="error",
                sort_timestamps=True, min_obs=3):
    """Load and validate a univariate series with a regular sampling frequency.

    Parameters
    ----------
    source: path, URL, file-like object or DataFrame with the two columns.
    frequency: pandas frequency string; inferred when None.
    missing: "error" (default) rejects missing timestamps and target values;
        "ffill" reindexes to the regular grid and carries the last past value forward.
    sort_timestamps: sort ascending (explicit); if False, unsorted input is an error.
    """
    if missing not in ("error", "ffill"):
        raise ValueError('missing must be "error" or "ffill".')
    frame = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    absent = [name for name in (timestamp_col, target_col) if name not in frame.columns]
    if absent:
        raise DataQualityError(f"CSV is missing required columns: {', '.join(absent)}.")
    if timestamp_col == target_col:
        raise DataQualityError("Timestamp and target columns must be different.")
    if frame.empty:
        raise DataQualityError("CSV contains no observations.")

    problems = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # format-inference notice; unparseable values are reported below
        timestamps = pd.to_datetime(frame[timestamp_col], errors="coerce")
    if timestamps.isna().any():
        problems.append(f"{int(timestamps.isna().sum())} missing or unparseable timestamps")
    raw_target = frame[target_col]
    numeric = pd.to_numeric(raw_target, errors="coerce")
    non_numeric = numeric.isna() & raw_target.notna()  # text that is not a number (blank cells are "missing")
    if non_numeric.any():
        problems.append(f"{int(non_numeric.sum())} non-numeric target values, first: {raw_target[non_numeric].iloc[0]!r}")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        problems.append(f"{int(np.isinf(values).sum())} infinite target values")
    if problems:
        raise DataQualityError("Data-quality problems: " + "; ".join(problems) + ".")

    series = pd.Series(values, index=pd.DatetimeIndex(timestamps))
    if not series.index.is_monotonic_increasing:
        if not sort_timestamps:
            raise DataQualityError("Timestamps are not in ascending order (sort_timestamps=False).")
        series = series.sort_index()
    if series.index.has_duplicates:
        duplicated = series.index[series.index.duplicated()]
        raise DataQualityError(
            f"{len(duplicated)} duplicate timestamps, first: {duplicated[0]}. Remove or aggregate them first."
        )
    if len(series) < min_obs:
        raise DataQualityError(f"At least {min_obs} observations are required; found {len(series)}.")

    freq = frequency if frequency is not None else pd.infer_freq(series.index) if len(series) >= 3 else None
    if freq is None:
        steps = series.index.to_series().diff().dropna()
        detail = ""
        if len(steps):
            common = steps.mode().iloc[0]
            detail = (f" {int((steps != common).sum())} of {len(steps)} intervals differ from the most common "
                      f"spacing ({common}), so the timestamps are irregular or have gaps.")
        raise DataQualityError(
            "Sampling frequency could not be inferred." + detail
            + " Fix the file, or pass frequency explicitly (for example 'h', '10min' or 'D') if the grid is regular."
        )
    grid = pd.date_range(series.index[0], series.index[-1], freq=freq)
    off_grid = int((~series.index.isin(grid)).sum())
    if off_grid:
        raise DataQualityError(f"{off_grid} timestamps do not lie on the regular {freq!r} grid.")
    n_gaps = len(grid) - len(series)
    if n_gaps and missing == "error":
        raise DataQualityError(
            f"{n_gaps} timestamps are missing from the regular {freq!r} grid. "
            'Use missing="ffill" to carry the last past value forward.'
        )
    series = series.reindex(grid)
    n_nan = int(series.isna().sum()) - n_gaps
    if n_nan and missing == "error":
        raise DataQualityError(
            f"{n_nan} missing target values. Use missing=\"ffill\" to carry the last past value forward."
        )
    n_imputed = 0
    if missing == "ffill":
        n_imputed = int(series.isna().sum())
        series = series.ffill()
    if series.isna().any():
        raise DataQualityError("The series starts with missing values that cannot be filled from the past.")
    series.index.name = timestamp_col
    series.name = target_col
    series.attrs["n_imputed"] = n_imputed  # forward-filled values (0 unless missing="ffill")
    return series


def describe_series(series):
    """Short data-quality summary for reports and the notebook."""
    return {
        "observations": int(len(series)),
        "start": str(series.index[0]),
        "end": str(series.index[-1]),
        "frequency": str(series.index.freq) if series.index.freq is not None else None,
        "missing_values": int(series.isna().sum()),
        "forward_filled_values": int(series.attrs.get("n_imputed", 0)),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
    }


def _check_sizes(**sizes):
    if any(not isinstance(value, (int, np.integer)) for value in sizes.values()):
        raise ValueError("n and split sizes must be integers.")
    if any(value < 1 for value in sizes.values()):
        raise ValueError("n and all split sizes must be positive.")


def walk_forward_splits(n, train_size, cal_size, test_size, step):
    """Yield fixed-size train/calibration/test index arrays without overlap."""
    _check_sizes(n=n, train_size=train_size, cal_size=cal_size, test_size=test_size, step=step)
    total = train_size + cal_size + test_size
    if total > n:
        raise ValueError("train_size + cal_size + test_size cannot exceed n.")
    for start in range(0, n - total + 1, step):
        train_end = start + train_size
        cal_end = train_end + cal_size
        yield (np.arange(start, train_end), np.arange(train_end, cal_end),
               np.arange(cal_end, cal_end + test_size))


def rolling_origins(n, train_size, val_size, cal_size, test_size, n_origins=3):
    """Chronological train / model-selection / bias / calibration / test blocks.

    ``val_size`` is divided into an initial model-selection block and a later,
    untouched bias-estimation block. This avoids reusing calibration observations
    to estimate the centring bias; it does not remove temporal dependence or
    establish exchangeability. Origins are spaced so the last one ends at the
    end of the series. Ranges are half-open.
    """
    _check_sizes(n=n, train_size=train_size, val_size=val_size, cal_size=cal_size,
                 test_size=test_size, n_origins=n_origins)
    total = train_size + val_size + cal_size + test_size
    if total > n:
        raise ValueError("train + validation + calibration + test sizes cannot exceed n.")
    step = 0 if n_origins == 1 else (n - total) // (n_origins - 1)
    origins = []
    for k in range(n_origins):
        s = k * step
        a = s + train_size
        b = a + val_size
        c = b + cal_size
        d = s + total
        tune_stop = a + max(1, val_size // 2)
        if tune_stop >= b:
            raise ValueError("val_size must be at least 2 to create separate model-selection and bias blocks.")
        origins.append({"origin": k, "train": (s, a), "val": (a, tune_stop),
                        "bias": (tune_stop, b), "cal": (b, c), "test": (c, d)})
    return origins


def chronological_split(n, train_frac=0.6, bias_frac=0.1, cal_frac=0.15):
    """Train / bias-estimation / calibration / replay boundaries for one series."""
    if not (0 < train_frac and 0 < bias_frac and 0 < cal_frac and
            train_frac + bias_frac + cal_frac < 1):
        raise ValueError("train_frac, bias_frac and cal_frac must be positive and sum to less than 1.")
    a = int(n * train_frac)
    b = a + int(n * bias_frac)
    c = b + int(n * cal_frac)
    if a < 1 or b <= a or c <= b or c >= n:
        raise ValueError("Series is too short for the requested split.")
    return (0, a), (a, b), (b, c), (c, n)
