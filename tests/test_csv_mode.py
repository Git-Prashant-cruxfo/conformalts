import numpy as np
import pandas as pd
import pytest

from conformalts.csv_mode import default_lags, run_csv_workflow
from conformalts.data import load_series


def make_series(n=400, freq="h"):
    rng = np.random.default_rng(0)
    index = pd.date_range("2025-01-01", periods=n, freq=freq)
    values = 10 + np.sin(np.arange(n) / 4) + 0.2 * rng.normal(size=n)
    return load_series(pd.DataFrame({"timestamp": index, "value": values}), "timestamp", "value")


def test_workflow_returns_replay_and_one_next_row():
    series = make_series()
    result = run_csv_workflow(series)
    replay, nxt = result["replay"], result["next"]
    assert len(replay) == 400 - int(400 * 0.8)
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


def test_lags_follow_the_sampling_frequency_and_history():
    assert max(default_lags(600, 9000)) == 1008
    assert max(default_lags(3600, 9000)) == 168
    assert max(default_lags(86400, 9000)) == 28
    assert default_lags(3600, 30) == (1, 2, 3, 6)  # lags longer than n_train // 5 are dropped
