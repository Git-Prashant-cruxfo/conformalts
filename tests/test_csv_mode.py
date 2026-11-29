import numpy as np
import pandas as pd
import pytest

from conformalts.csv_mode import (candidate_lags, csv_columns, default_lags, frequency_seconds, run_csv_workflow,
                                  select_single_upload)
from conformalts.data import DataQualityError, load_series


def make_series(n=400, freq="h"):
    rng = np.random.default_rng(0)
    index = pd.date_range("2025-01-01", periods=n, freq=freq)
    values = 10 + np.sin(np.arange(n) / 4) + 0.2 * rng.normal(size=n)
    return load_series(pd.DataFrame({"timestamp": index, "value": values}), "timestamp", "value")


def test_workflow_returns_replay_and_one_next_row():
    series = make_series()
    result = run_csv_workflow(series)
    replay, nxt = result["replay"], result["next"]
    assert len(replay) == 400 - int(400 * (0.6 + 0.1 + 0.15))
    assert len(nxt) == 1 and nxt["timestamp"].iloc[0] == series.index[-1] + series.index.freq
    assert replay["timestamp"].iloc[0] > series.index[int(400 * 0.8) - 1]
    assert (nxt["aci_lower"] <= nxt["aci_upper"]).all()
    assert set(result["replay_coverage"]) == {"gaussian", "split_conformal", "aci"}


def test_next_interval_uses_aci_state_after_the_replay():
    series = make_series()
    slow = run_csv_workflow(series, gamma=0.0001)["next"]["aci_alpha_t"].iloc[0]
    fast = run_csv_workflow(series, gamma=0.2)["next"]["aci_alpha_t"].iloc[0]
    assert slow != fast  # the replay outcomes moved the state, so gamma matters


def test_short_series_is_rejected():
    with pytest.raises(ValueError, match="At least"):
        run_csv_workflow(make_series(100))


@pytest.mark.parametrize("freq, seconds, per_day", [("10min", 600, 144), ("5min", 300, 288), ("h", 3600, 24)])
def test_subdaily_lags_follow_the_cadence(freq, seconds, per_day):
    assert frequency_seconds(freq) == seconds
    lags = default_lags(seconds, 9000)
    assert lags == tuple(sorted(set(lags))) and len(set(lags)) == len(lags)  # sorted, no duplicates
    assert {1, per_day // 4, per_day // 2, per_day, 2 * per_day, 7 * per_day} <= set(lags)
    assert max(lags) == 7 * per_day  # weekly lag: 168 hourly, 1008 ten-minute, 2016 five-minute steps


def test_daily_lags_are_weekly_multiples_and_the_annual_lag_needs_three_years():
    assert frequency_seconds("D") == 86400
    assert default_lags(86400, 9000) == (1, 2, 3, 7, 14, 28, 365)
    assert default_lags(86400, 1000) == (1, 2, 3, 7, 14, 28)  # 3 * 365 > 1000: annual lag dropped
    assert frequency_seconds("MS") > 28 * 86400 and 12 in default_lags(frequency_seconds("MS"), 120)


def test_seasonal_lags_are_dropped_when_the_history_cannot_support_them():
    assert default_lags(3600, 120) == (1, 2, 3, 6, 12, 24)  # one week needs 3 * 168 observations
    assert default_lags(600, 120) == (1, 2, 3, 36)  # no daily lag (needs 432 observations)
    assert default_lags(300, 100) == (1, 2, 3)  # documented fallback for short histories
    assert default_lags(3600, 31) == (1,)  # smallest supported history: only lag 1
    for n_train in (40, 120, 500, 3000):
        for seconds in (300, 600, 3600, 86400):
            lags = default_lags(seconds, n_train)
            assert max(lags) < n_train and n_train - max(lags) >= 30  # never longer than the history allows


def test_cadence_that_does_not_divide_a_day_gets_only_short_lags():
    assert candidate_lags(7 * 60) == (1, 2, 3)  # 7-minute data: a daily lag is off the sampling grid


def test_explicit_lags_override_the_automatic_choice():
    assert default_lags(3600, 9000, lags=(5, 1, 20)) == (1, 5, 20)
    series = make_series(400, "h")
    result = run_csv_workflow(series, lags=(1, 2, 24))
    assert result["lags"] == (1, 2, 24) and result["dropped_lags"] == ()
    with pytest.raises(ValueError, match="duplicates"):
        default_lags(3600, 9000, lags=(1, 1, 2))
    with pytest.raises(ValueError, match="positive integers"):
        default_lags(3600, 9000, lags=(0, 2))
    with pytest.raises(ValueError, match="Insufficient history for lag 500"):
        default_lags(3600, 300, lags=(1, 500))
    assert default_lags(3600, 9000, lags=(x for x in (1, 5, 24))) == (1, 5, 24)
    with pytest.raises(ValueError, match="positive integers"):
        default_lags(3600, 9000, lags=(x for x in (1, 1.5, 24)))


def test_invalid_frequency_and_insufficient_history_raise_clear_errors():
    for bad in (0, -5, float("nan"), float("inf"), None, "x"):
        with pytest.raises(ValueError):
            candidate_lags(bad) if not isinstance(bad, (type(None), str)) else frequency_seconds(bad)
    with pytest.raises(ValueError, match="Invalid sampling frequency"):
        frequency_seconds("not-a-frequency")
    with pytest.raises(ValueError, match="Unsupported sampling frequency"):
        frequency_seconds("B")  # business days: pass lags explicitly instead
    with pytest.raises(ValueError, match="Insufficient history"):
        default_lags(3600, 20)
    with pytest.raises(ValueError, match="At least 200 observations"):
        run_csv_workflow(make_series(150))


def test_workflow_reports_which_seasonal_lags_were_dropped():
    result = run_csv_workflow(make_series(240, "h"))  # train block of 144 hourly observations
    assert max(result["lags"]) <= 144 // 3 and 168 in result["dropped_lags"]
    assert all(lag * 3 <= 144 for lag in result["lags"])


def test_daily_and_ten_minute_uploads_run_end_to_end():
    for freq in ("D", "10min", "5min"):
        result = run_csv_workflow(make_series(400, freq))
        assert len(result["next"]) == 1 and np.isfinite(result["next"]["aci_lower"].iloc[0])


def test_exactly_one_uploaded_file_is_required():
    assert select_single_upload({"a.csv": b"x"}) == ("a.csv", b"x")
    with pytest.raises(ValueError, match="No file"):
        select_single_upload({})
    with pytest.raises(ValueError, match="exactly one CSV"):
        select_single_upload({"a.csv": b"x", "b.csv": b"y"})
    with pytest.raises(ValueError, match="not a .csv"):
        select_single_upload({"notes.txt": b"x"})


def test_columns_are_listed_and_upload_validation_explains_rejections():
    assert csv_columns(b"when,reading,site\n2025-01-01,1,a\n") == ["when", "reading", "site"]
    frame = pd.DataFrame({"t": pd.date_range("2025-01-01", periods=5, freq="h"), "v": [1, 2, "n/a", 4, 5]})
    with pytest.raises(DataQualityError, match="non-numeric target values, first: 'n/a'"):
        load_series(frame, "t", "v")
    with pytest.raises(DataQualityError, match="must be different"):
        load_series(frame, "t", "t")
    irregular = pd.DataFrame({"t": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-04", "2025-01-09"]),
                              "v": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(DataQualityError, match="intervals differ from the most common spacing"):
        load_series(irregular, "t", "v")
    assert load_series(pd.DataFrame({"t": pd.date_range("2025-01-01", periods=5, freq="h"), "v": [1.0] * 5}),
                       "t", "v").attrs["n_imputed"] == 0
