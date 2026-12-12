import numpy as np
import pytest

from conformalts import config
from conformalts.experiments import apply_shift, interval_streams, run_dataset, summarize
from conformalts.models import fit_forecaster

LAGS = (1, 2, 6)


def synthetic(n=900, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 5 + np.sin(2 * np.pi * t / 24) + 0.3 * rng.normal(size=n)


@pytest.fixture(scope="module")
def fitted():
    values = synthetic()
    model, _ = fit_forecaster(values[:500], LAGS, n_estimators=40)
    return values, model


def run(values, model):
    return interval_streams(values, model, LAGS, (500, 600), (600, 700), (700, 900))


def test_all_methods_share_the_same_test_timestamps_and_forecasts(fitted):
    values, model = fitted
    out = run(values, model)
    assert len(out["test_idx"]) == 200
    assert out["bias_residuals"].size == 100 and out["cal_residuals"].size == 100
    assert np.isfinite(out["bias"])
    names = list(out["intervals"])
    assert {"gaussian", "split_conformal", "aci_gamma_0.01"} <= set(names)
    for name in names:
        lo, hi = out["intervals"][name]
        assert lo.shape == hi.shape == out["y"].shape == out["yhat"].shape


def test_changing_a_future_target_changes_no_earlier_forecast_or_interval(fitted):
    values, model = fitted
    base = run(values, model)
    k = 800  # absolute index inside the test stream
    altered = values.copy()
    altered[k] += 100.0
    changed = run(altered, model)
    cut = k - 700 + 1  # test positions <= k: forecast and interval are built before values[k] is read
    np.testing.assert_array_equal(base["yhat"][:cut], changed["yhat"][:cut])
    for name in base["intervals"]:
        for b, c in zip(base["intervals"][name], changed["intervals"][name]):
            np.testing.assert_array_equal(b[:cut], c[:cut])
    assert not np.array_equal(base["yhat"][cut:], changed["yhat"][cut:])


def test_calibration_data_is_not_affected_by_the_test_stream(fitted):
    values, model = fitted
    altered = values.copy()
    altered[700:] += 50.0
    np.testing.assert_array_equal(run(values, model)["cal_residuals"], run(altered, model)["cal_residuals"])


def test_shifts_use_training_statistics_and_touch_only_the_test_stream():
    values = np.arange(100, dtype=float)
    level = apply_shift(values, 60, 100, 80, "level", 1.0, train_mean=10.0, train_std=3.0)
    np.testing.assert_array_equal(level[:80], values[:80])
    np.testing.assert_allclose(level[80:], values[80:] + 3.0)
    scale = apply_shift(values, 60, 100, 80, "scale", 2.0, train_mean=10.0, train_std=3.0)
    np.testing.assert_array_equal(scale[:80], values[:80])
    np.testing.assert_allclose(scale[80:], 10.0 + 2.0 * (values[80:] - 10.0))
    np.testing.assert_array_equal(apply_shift(values, 60, 100, 80, "natural", 0, 10.0, 3.0), values)
    assert values[85] == 85.0  # the input is never mutated


def test_experiment_grid_is_reproducible_and_has_every_scenario():
    class Spec:
        key, lags, window = "synthetic", LAGS, 24
        seasonal_period, train_size, val_size, cal_size, test_size = 24, 300, 60, 100, 200

    values = synthetic(1000)
    a = run_dataset(values, Spec, n_origins=2, keep_streams=False)
    b = run_dataset(values, Spec, n_origins=2, keep_streams=False)
    pdf = __import__("pandas").testing
    pdf.assert_frame_equal(a[0], b[0])
    interval_df = a[0]
    assert set(interval_df.columns) == {
        "dataset", "origin", "scenario", "magnitude", "change_point", "method", "is_sensitivity", "coverage",
        "mean_width", "interval_score", "pre_coverage", "post_coverage", "pre_width", "post_width",
        "width_inflation", "post_coverage_deficit", "excess_misses", "recovered", "recovery_time", "boundary_rate",
    }
    assert set(a[1].columns) == {
        "dataset", "origin", "scenario", "magnitude", "change_point", "forecaster", "mae", "rmse",
    }
    assert set(a[2].columns) == {"n_estimators", "val_rmse", "dataset", "origin", "selected"}
    assert set(interval_df["scenario"]) == {"natural", "level", "scale"}
    assert interval_df["origin"].nunique() == 2
    summary = summarize(interval_df)
    assert set(summary.columns) == {
        "dataset", "scenario", "magnitude", "method",
        "coverage_mean", "coverage_std", "mean_width_mean", "mean_width_std",
        "interval_score_mean", "interval_score_std", "pre_coverage_mean", "pre_coverage_std",
        "post_coverage_mean", "post_coverage_std", "pre_width_mean", "pre_width_std",
        "post_width_mean", "post_width_std", "width_inflation_mean", "width_inflation_std",
        "post_coverage_deficit_mean", "post_coverage_deficit_std", "excess_misses_mean",
        "excess_misses_std", "boundary_rate_mean", "boundary_rate_std", "n_origins", "n_recovered",
        "recovery_time_mean",
    }
    assert len(summary) == interval_df.groupby(["scenario", "magnitude", "method"]).ngroups
    assert (a[2].groupby("origin")["selected"].sum() == 1).all()


def test_week2_baseline_runs_only_natural_gaussian_and_split_conformal():
    class Spec:
        key, lags, window = "synthetic", LAGS, 24
        seasonal_period, train_size, val_size, cal_size, test_size = 24, 300, 60, 100, 200

    interval_df, point_df, _, streams = run_dataset(
        synthetic(1000),
        Spec,
        n_origins=2,
        scenarios=(("natural", 0.0),),
        gammas=(),
    )

    assert set(interval_df["scenario"]) == {"natural"}
    assert set(interval_df["method"]) == {"gaussian", "split_conformal"}
    assert set(point_df["forecaster"]) == {"seasonal_naive", "lightgbm"}
    assert interval_df["origin"].nunique() == 2
    assert all(set(stream["intervals"]) == {"gaussian", "split_conformal"} for stream in streams.values())


def test_explicit_full_research_mode_preserves_complete_grid():
    class Spec:
        key, lags, window = "synthetic", LAGS, 24
        seasonal_period, train_size, val_size, cal_size, test_size = 24, 300, 60, 100, 200

    interval_df, _, _, _ = run_dataset(
        synthetic(1000),
        Spec,
        n_origins=2,
        scenarios=(("natural", 0.0), ("level", 0.5), ("scale", 1.5)),
        gammas=(0.01, 0.02),
    )

    assert set(interval_df["scenario"]) == {"natural", "level", "scale"}
    assert set(interval_df["method"]) == {
        "gaussian",
        "split_conformal",
        "aci_gamma_0.01",
        "aci_gamma_0.02",
    }
