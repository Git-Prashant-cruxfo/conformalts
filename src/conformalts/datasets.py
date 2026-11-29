"""Download helpers for the two benchmark datasets (raw files are never committed)."""

import io
import os
import urllib.request
import zipfile

import pandas as pd

from .config import DATASETS
from .data import load_series


def _fetch(url, timeout=60):
    request = urllib.request.Request(url, headers={"User-Agent": "conformalts"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _read_frame(payload, url):
    if url.endswith(".zip") or payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise ValueError("The downloaded archive contains no CSV file.")
            with archive.open(names[0]) as handle:
                return pd.read_csv(handle)
    return pd.read_csv(io.BytesIO(payload))


def load_dataset(key, source=None, cache_dir=None):
    """Return the validated univariate target series for ``key`` ("etth1" or "appliances").

    ``source`` may be a local CSV path (e.g. an uploaded file); otherwise each URL in the
    dataset spec is tried in order. Only the timestamp and target columns are kept.
    """
    spec = DATASETS[key]
    columns = [spec.timestamp_col, spec.target_col]
    if source is not None:
        frame = pd.read_csv(source)
    else:
        cache = os.path.join(cache_dir, f"{key}.csv") if cache_dir else None
        if cache and os.path.exists(cache):
            frame = pd.read_csv(cache)
        else:
            errors = []
            frame = None
            for url in spec.urls:
                try:
                    frame = _read_frame(_fetch(url), url)
                    break
                except Exception as error:  # network or format problems: try the next source
                    errors.append(f"{url}: {error}")
            if frame is None:
                raise RuntimeError("Could not download " + spec.name + ":\n" + "\n".join(errors)
                                   + "\nDownload the CSV manually and pass source=<path>.")
            if cache:
                os.makedirs(cache_dir, exist_ok=True)
                frame[columns].to_csv(cache, index=False)
    return load_series(frame[columns], spec.timestamp_col, spec.target_col, spec.frequency)
