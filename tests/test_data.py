from io import StringIO

import numpy as np
import pandas as pd
import pytest

from conformalts.data import (
    DataQualityError,
    chronological_split,
    load_series,
    rolling_origins,
    walk_forward_splits,
)


def csv(*rows, header="timestamp,value"):
    return StringIO(header + "\n" + "\n".join(rows) + "\n")


def test_load_series_sorts_and_validates_regular_frequency():
    series = load_series(csv("2025-01-01 02:00,3", "2025-01-01 00:00,1", "2025-01-01 01:00,2"),
                         "timestamp", "value")
    np.testing.assert_array_equal(series.to_numpy(), [1.0, 2.0, 3.0])
    assert series.index.freq is not None


def test_unsorted_input_rejected_when_sorting_is_off():
    with pytest.raises(DataQualityError, match="ascending"):
        load_series(csv("2025-01-01 01:00,2", "2025-01-01 00:00,1", "2025-01-01 02:00,3"),
                    "timestamp", "value", frequency="h", sort_timestamps=False)


def test_duplicate_timestamps_are_rejected():
    with pytest.raises(DataQualityError, match="duplicate"):
        load_series(csv("2025-01-01 00:00,1", "2025-01-01 00:00,2", "2025-01-01 01:00,3"),
                    "timestamp", "value", frequency="h")


def test_missing_timestamp_is_rejected_by_default():
    with pytest.raises(DataQualityError, match="missing from the regular"):
        load_series(csv("2025-01-01 00:00,1", "2025-01-01 01:00,2", "2025-01-01 03:00,4"),
                    "timestamp", "value", frequency="h")


def test_missing_target_is_rejected_by_default():
    with pytest.raises(DataQualityError, match="missing target"):
        load_series(csv("2025-01-01 00:00,1", "2025-01-01 01:00,", "2025-01-01 02:00,3"),
                    "timestamp", "value", frequency="h")


def test_irregular_frequency_requires_explicit_frequency():
    with pytest.raises(DataQualityError, match="frequency"):
        load_series(csv("2025-01-01,1", "2025-01-02,2", "2025-01-04,4"), "timestamp", "value")


def test_off_grid_timestamp_is_rejected():
    with pytest.raises(DataQualityError, match="regular"):
        load_series(csv("2025-01-01 00:00,1", "2025-01-01 00:30,2", "2025-01-01 02:00,3"),
                    "timestamp", "value", frequency="h")


def test_required_columns_and_invalid_values_are_reported():
    with pytest.raises(DataQualityError, match="missing required columns"):
        load_series(csv("2025-01-01,1", header="a,b"), "timestamp", "value")
    with pytest.raises(DataQualityError, match="unparseable"):
        load_series(csv("not-a-date,1", "2025-01-01 01:00,2", "2025-01-01 02:00,3"), "timestamp", "value")
    with pytest.raises(DataQualityError, match="infinite"):
        load_series(csv("2025-01-01 00:00,inf", "2025-01-01 01:00,2", "2025-01-01 02:00,3"),
                    "timestamp", "value", frequency="h")


def test_ffill_imputation_uses_only_past_values():
    rows = ["2025-01-01 00:00,1", "2025-01-01 02:00,9", "2025-01-01 03:00,4"]
    filled = load_series(csv(*rows), "timestamp", "value", frequency="h", missing="ffill")
    assert filled.iloc[1] == 1.0  # the gap takes the previous value, not 9 or an average
    rows[2] = "2025-01-01 03:00,123"  # changing a later value must not alter earlier fills
    again = load_series(csv(*rows), "timestamp", "value", frequency="h", missing="ffill")
    np.testing.assert_array_equal(filled.iloc[:3].to_numpy(), again.iloc[:3].to_numpy())


def test_ffill_cannot_fill_a_leading_gap():
    with pytest.raises(DataQualityError, match="starts with missing"):
        load_series(csv("2025-01-01 00:00,", "2025-01-01 01:00,2", "2025-01-01 02:00,3"),
                    "timestamp", "value", frequency="h", missing="ffill")


@pytest.mark.parametrize("freq", ["h", "10min", "D", "15min"])
def test_different_sampling_frequencies_are_inferred(freq):
    index = pd.date_range("2025-01-01", periods=10, freq=freq)
    frame = pd.DataFrame({"timestamp": index, "value": np.arange(10.0)})
    series = load_series(frame, "timestamp", "value")
    assert series.index.freq == index.freq and len(series) == 10


def test_walk_forward_splits_are_chronological_and_disjoint():
    train, calibration, test = next(walk_forward_splits(20, 10, 4, 3, 2))
    assert train[-1] < calibration[0] < calibration[-1] < test[0]
    with pytest.raises(ValueError, match="cannot exceed"):
        list(walk_forward_splits(5, 3, 2, 1, 1))


def test_rolling_origins_are_ordered_non_overlapping_blocks_ending_at_n():
    origins = rolling_origins(1000, 400, 100, 100, 200, n_origins=3)
    assert len(origins) == 3 and origins[-1]["test"][1] == 1000
    for origin in origins:
        assert origin["train"][1] == origin["val"][0]
        assert origin["val"][1] == origin["bias"][0]
        assert origin["bias"][1] == origin["cal"][0]
        assert origin["cal"][1] == origin["test"][0]
    assert origins[0]["test"][0] < origins[1]["test"][0] < origins[2]["test"][0]
    with pytest.raises(ValueError, match="cannot exceed"):
        rolling_origins(100, 50, 20, 20, 20)


def test_chronological_split_has_separate_bias_and_calibration_blocks():
    train, bias, cal, replay = chronological_split(100, 0.6, 0.1, 0.15)
    assert train == (0, 60) and bias == (60, 70) and cal == (70, 85) and replay == (85, 100)
