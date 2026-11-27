from io import StringIO

import numpy as np
import pytest

from conformalts.data import load_series, walk_forward_splits


def test_load_series_sorts_timestamps_and_interpolates_interior_gap():
    source = StringIO(
        "timestamp,value\n"
        "2025-01-01 02:00,3\n"
        "2025-01-01 00:00,1\n"
        "2025-01-01 03:00,4\n"
    )
    series = load_series(source, "timestamp", "value", frequency="h")
    np.testing.assert_array_equal(series.to_numpy(), np.array([1.0, 2.0, 3.0, 4.0]))


def test_load_series_requires_frequency_when_it_cannot_be_inferred():
    source = StringIO(
        "timestamp,value\n"
        "2025-01-01,1\n"
        "2025-01-02,2\n"
        "2025-01-04,4\n"
    )
    with pytest.raises(ValueError, match="frequency"):
        load_series(source, "timestamp", "value")


def test_walk_forward_splits_are_chronological_and_disjoint():
    train, calibration, test = next(walk_forward_splits(20, 10, 4, 3, 2))
    np.testing.assert_array_equal(train, np.arange(0, 10))
    np.testing.assert_array_equal(calibration, np.arange(10, 14))
    np.testing.assert_array_equal(test, np.arange(14, 17))
    assert train[-1] < calibration[0] < calibration[-1] < test[0]


def test_walk_forward_splits_reject_impossible_sizes():
    with pytest.raises(ValueError, match="cannot exceed"):
        list(walk_forward_splits(5, 3, 2, 1, 1))
