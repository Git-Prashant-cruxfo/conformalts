"""Build ConformalTS_Colab.ipynb from the tested modules in src/conformalts.

The notebook is standalone (it does not need this repository): the module source is
embedded in one cell so the notebook and the tests always run the same code.
Run:  python tools/build_notebook.py
"""

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULES = ["config", "data", "datasets", "models", "conformal", "metrics", "experiments", "csv_mode"]


def embedded_source():
    parts = ["# --- ConformalTS library code (generated from src/conformalts; do not edit here) ---"]
    for name in MODULES:
        text = (ROOT / "src" / "conformalts" / f"{name}.py").read_text()
        text = re.sub(r'^""".*?"""\n', "", text, count=1, flags=re.S)           # module docstring
        text = re.sub(r"^from \.[\w.]* import .*\n", "", text, flags=re.M)      # relative imports (flat namespace)
        text = re.sub(r"^from \. import .*\n", "", text, flags=re.M)
        parts.append(f"\n# ===== {name}.py =====\n{text.strip()}\n")
        if name == "config":
            parts.append("import types as _types\nconfig = _types.SimpleNamespace(**{k: v for k, v in list(globals().items()) if k.isupper()})\n")
        if name == "metrics":
            names = [n for n in re.findall(r"^def ([a-z]\w*)", text, flags=re.M)]
            parts.append("metrics = _types.SimpleNamespace(" + ", ".join(f"{n}={n}" for n in names) + ")\n")
    return "\n".join(parts)


_COUNTER = [0]


def _cell_id():
    _COUNTER[0] += 1
    return f"conformalts-{_COUNTER[0]:03d}"


def md(text):
    return {"cell_type": "markdown", "id": _cell_id(), "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "id": _cell_id(), "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


HEADER = md("""
# ConformalTS: Reliable Time-Series Forecasting under Distribution Shift

**Research question.** How do Gaussian residual intervals, Split Conformal Prediction and Adaptive Conformal
Inference (ACI) compare in coverage, interval efficiency and adaptation behaviour when time-series data has
temporal dependence and distribution shifts?

All three methods share one LightGBM forecaster, one chronological calibration block and the same test
timestamps. Nominal coverage is 90%. Everything here is an *empirical measurement*, not a guarantee: split
conformal's finite-sample guarantee needs exchangeability, and ACI is a bounded practical implementation.

The notebook has two modes. **Research mode** (sections 1 to 6) reproduces the report's tables and plots.
**CSV upload mode** (section 7) gives a one-step-ahead forecast for your own series.
Run it top to bottom in a fresh Colab session (Runtime > Run all).
""")

SETUP = code("""
%pip -q install lightgbm
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import os, io, urllib.request, zipfile
from statistics import NormalDist
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
""")

LIB_MD = md("""
## 0. Library code

One cell containing the tested functions (data validation, forecasters, the three interval methods,
metrics and the experiment grid). Configuration (nominal level, gamma values, shift sizes, lag sets,
split sizes) is at the top of this cell and was fixed before the final test results were inspected.
""")

LOAD_MD = md("""
## 1. Data: download, validation, exploration

ETTh1 (transformer oil temperature `OT`, hourly) and UCI Appliances (`Appliances`, Wh, 10-minute).
If a download fails, upload the CSV by hand when prompted. Only the timestamp and target columns are used.
""")

LOAD = code("""
def get_dataset(key):
    try:
        return load_dataset(key)
    except Exception as error:
        print(f"Download failed for {key}: {error}")
        try:
            from google.colab import files
            print("Upload the CSV file for", DATASETS[key].name)
            uploaded = files.upload()
            return load_dataset(key, source=io.BytesIO(next(iter(uploaded.values()))))
        except ImportError:
            raise

DATA_KEYS = ["etth1", "appliances"]   # set to one key to run a single dataset
series = {key: get_dataset(key) for key in DATA_KEYS}
summary = pd.DataFrame({key: describe_series(s) for key, s in series.items()}).T
display(summary)
for key, s in series.items():
    spec = DATASETS[key]
    print(f"{spec.name}: {len(s)} observations, target {spec.target_col} [{spec.units}]. {spec.description}")
fig, axes = plt.subplots(len(series), 1, figsize=(11, 3 * len(series)))
for ax, (key, s) in zip(np.atleast_1d(axes), series.items()):
    s.plot(ax=ax, lw=0.6); ax.set_title(DATASETS[key].name); ax.set_xlabel("")
plt.tight_layout(); plt.show()
""")

RUN_MD = md("""
## 2. Experiment grid

For each dataset: three chronological rolling origins, each with training, validation, calibration and test
blocks (sizes are printed below). Five scenarios: natural holdout, level shift (+0.5 and +1.0 training SD),
and scale shift (x1.5 and x2.0 deviations from the training mean). Shifts start halfway through the test
stream and use training-only statistics. Validation data only picks LightGBM `n_estimators`.
ACI uses gamma = 0.01 (primary) with 0.005 and 0.02 as pre-declared sensitivity checks.
""")

RUN = code("""
results = {}
for key, s in series.items():
    spec = DATASETS[key]
    origins = rolling_origins(len(s), spec.train_size, spec.val_size, spec.cal_size, spec.test_size, N_ORIGINS)
    print(spec.name)
    for o in origins:
        bounds = {k: (s.index[o[k][0]], s.index[o[k][1] - 1]) for k in ("train", "val", "cal", "test")}
        print(f"  origin {o['origin']}: " + " | ".join(
            f"{k} n={o[k][1]-o[k][0]} {bounds[k][0]:%Y-%m-%d} to {bounds[k][1]:%Y-%m-%d}" for k in bounds))
    results[key] = run_dataset(s.to_numpy(), spec)
interval_df = pd.concat([r[0] for r in results.values()], ignore_index=True)
point_df = pd.concat([r[1] for r in results.values()], ignore_index=True)
selection_df = pd.concat([r[2] for r in results.values()], ignore_index=True)
summary_df = summarize(interval_df)
os.makedirs("results", exist_ok=True)
interval_df.to_csv("results/per_origin_interval_metrics.csv", index=False)
point_df.to_csv("results/point_forecast_metrics.csv", index=False)
selection_df.to_csv("results/validation_model_selection.csv", index=False)
summary_df.to_csv("results/summary_across_origins.csv", index=False)
print("Saved per-origin and summary tables to ./results/")
""")

TABLES_MD = md("""
## 3. Result tables

Point forecasts, then interval metrics: per-origin rows are in `results/per_origin_interval_metrics.csv`; the
tables below give the mean and standard deviation across origins. Treat differences smaller than the
across-origin spread as unresolved: three origins do not support significance claims.
""")

TABLES = code("""
point_summary = point_df.groupby(["dataset", "scenario", "magnitude", "forecaster"])[["mae", "rmse"]].agg(["mean", "std"]).round(3)
display(point_summary)
cols = ["coverage", "mean_width", "interval_score", "post_coverage", "width_inflation", "post_coverage_deficit", "excess_misses"]
primary = summary_df[~summary_df["method"].isin(["aci_gamma_0.005", "aci_gamma_0.02"])]
for key in series:
    print(DATASETS[key].name)
    part = primary[primary["dataset"] == key].set_index(["scenario", "magnitude", "method"])
    table = pd.DataFrame({c: part[f"{c}_mean"].round(3).astype(str) + " +/- " + part[f"{c}_std"].round(3).astype(str) for c in cols})
    table["recovered (of 3)"] = part["n_recovered"]
    table["recovery_time_mean"] = part["recovery_time_mean"].round(1)
    display(table)
""")

SENS = code("""
sens = summary_df[summary_df["method"].str.startswith("aci_gamma_")]
display(sens.pivot_table(index=["dataset", "scenario", "magnitude"], columns="method",
                         values=["post_coverage_mean", "mean_width_mean", "boundary_rate_mean"]).round(3))
""")

PLOTS_MD = md("""
## 4. Diagnostics and plots

Residual diagnostics for the Gaussian baseline (its normality and stability assumptions), then the
coverage-versus-width trade-off and rolling coverage around the shift point.
""")

PLOT_RESID = code("""
fig, axes = plt.subplots(len(series), 2, figsize=(10, 3.6 * len(series)))
axes = np.atleast_2d(axes)
for row, key in zip(axes, series):
    st = results[key][3][(0, "natural", 0.0)]
    r = st["cal_residuals"] - st["bias"]
    row[0].hist(r, bins=50, density=True, alpha=0.7)
    grid = np.linspace(r.min(), r.max(), 200)
    row[0].plot(grid, np.exp(-0.5 * (grid / r.std(ddof=1)) ** 2) / (r.std(ddof=1) * np.sqrt(2 * np.pi)), "r")
    row[0].set_title(f"{key}: calibration residuals vs normal fit (origin 0)")
    probs = (np.arange(1, r.size + 1) - 0.5) / r.size
    theory = np.array([NormalDist().inv_cdf(p) for p in probs]) * r.std(ddof=1)
    row[1].plot(theory, np.sort(r), ".", ms=3); row[1].plot(theory, theory, "r")
    row[1].set_title(f"{key}: normal Q-Q plot"); row[1].set_xlabel("normal quantiles"); row[1].set_ylabel("residual quantiles")
plt.tight_layout(); plt.show()
""")

PLOT_TRADE = code("""
fig, axes = plt.subplots(1, len(series), figsize=(6 * len(series), 4.5), squeeze=False)
markers = {"gaussian": "s", "split_conformal": "o", "aci_gamma_0.01": "^"}
for ax, key in zip(axes[0], series):
    part = primary[primary["dataset"] == key]
    for method, mk in markers.items():
        p = part[part["method"] == method]
        ax.scatter(p["mean_width_mean"], p["coverage_mean"], marker=mk, s=60, label=method)
        for _, r in p.iterrows():
            ax.annotate(f"{r['scenario'][0]}{r['magnitude']:g}", (r["mean_width_mean"], r["coverage_mean"]), fontsize=7)
    ax.axhline(0.9, color="k", ls="--", lw=0.8); ax.set_title(f"{key}: coverage vs width (labels: n=natural, l=level, s=scale)")
    ax.set_xlabel("mean interval width"); ax.set_ylabel("empirical coverage")
axes[0][0].legend(); plt.tight_layout(); plt.show()
""")

PLOT_ROLL = code("""
shift_case = ("scale", 2.0)   # change to ("level", 1.0) etc. to inspect other conditions
for key, s in series.items():
    spec = DATASETS[key]
    st = results[key][3][(0, shift_case[0], shift_case[1])]
    cp = int(CHANGE_POINT_FRACTION * len(st["y"]))
    fig, (a, b, c) = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    t = np.arange(len(st["y"]))
    for name, label in [("gaussian", "Gaussian"), ("split_conformal", "Split conformal"), ("aci_gamma_0.01", "ACI (gamma=0.01)")]:
        lo, hi = st["intervals"][name]
        b.plot(t, rolling_coverage(st["y"], lo, hi, spec.window), label=label)
        c.plot(t, hi - lo, label=label)
    a.plot(t, st["y"], lw=0.7, label="observed"); a.plot(t, st["yhat"], lw=0.7, label="LightGBM forecast")
    lo, hi = st["intervals"]["aci_gamma_0.01"]; a.fill_between(t, lo, hi, alpha=0.2, label="ACI interval")
    for ax in (a, b, c): ax.axvline(cp, color="r", ls=":")
    b.axhline(0.9, color="k", ls="--", lw=0.8); b.axhspan(*RECOVERY_BAND, alpha=0.1, color="g")
    a.set_title(f"{key}: {shift_case[0]} shift x{shift_case[1]}, origin 0 (red line = change point)"); a.legend(ncol=3)
    b.set_ylabel(f"rolling coverage ({spec.window} obs)"); b.legend(); c.set_ylabel("interval width"); c.set_xlabel("test step")
    plt.tight_layout(); plt.show()
""")

PLOT_ALPHA = code("""
for key in series:
    st = results[key][3][(0, shift_case[0], shift_case[1])]
    plt.figure(figsize=(10, 3))
    for name in ("aci_gamma_0.005", "aci_gamma_0.01", "aci_gamma_0.02"):
        plt.plot(st["alpha_paths"][name], label=name)
    plt.axhline(0.1, color="k", ls="--", lw=0.8); plt.axvline(int(CHANGE_POINT_FRACTION * len(st["y"])), color="r", ls=":")
    plt.title(f"{key}: ACI alpha_t path under {shift_case[0]} shift x{shift_case[1]}"); plt.legend(); plt.show()
""")

REPRO = md("""
## 5. Reproducibility notes

* LightGBM uses a fixed seed, `deterministic=True` and a single thread, so reruns match exactly on the same
  library versions.
* Per-origin metrics, the across-origin summary and the validation selections are saved in `./results/`.
* The `recovery_time` diagnostic is defined in `metrics.recovery_time`: observations from the shift point
  until trailing one-day coverage leaves and then returns to the 85 to 95% band (0 if it never leaves,
  not reported if it never returns). It is descriptive, not a guarantee.
""")

CSV_MD = md("""
## 7. CSV upload mode: one-step-ahead forecast for your own series

Upload a CSV with one timestamp column and one numeric target column. The workflow
1. validates columns, timestamps, sampling frequency, missing values and minimum history;
2. splits the history chronologically into training, calibration and a historical online replay;
3. fits LightGBM on the training block only;
4. replays the history one step at a time, updating ACI only with outcomes already revealed;
5. returns a forecast with Gaussian, Split Conformal and ACI intervals for the next observation;
6. lets you download the result as CSV.

**Read this.** ACI needs actual outcomes to update. A single next-step interval does not guarantee coverage for an
arbitrary series, and intervals further ahead are not produced because their outcomes would not yet be known.
""")

CSV = code("""
# Configure your file here. Either upload in Colab or point CSV_SOURCE at a path / file-like object.
TIMESTAMP_COLUMN = "date"
TARGET_COLUMN = "value"
FREQUENCY = None          # e.g. "h", "10min", "D"; None = infer
MISSING = "error"         # "error" rejects gaps/missing values; "ffill" carries the last past value forward
CSV_SOURCE = None
if CSV_SOURCE is None:
    try:
        from google.colab import files
        up = files.upload()
        CSV_SOURCE = io.BytesIO(next(iter(up.values())))
    except ImportError:
        raise SystemExit("Set CSV_SOURCE to a local path or file object (not running in Colab).")
user_series = load_series(CSV_SOURCE, TIMESTAMP_COLUMN, TARGET_COLUMN, FREQUENCY, missing=MISSING)
display(pd.Series(describe_series(user_series)))
csv_result = run_csv_workflow(user_series)
print("Lags used:", csv_result["lags"])
print("Coverage on the historical replay:", {k: round(v, 3) for k, v in csv_result["replay_coverage"].items()})
print("ACI boundary rate:", round(csv_result["aci_boundary_rate"], 4))
display(csv_result["next"].T)
""")

CSV_EXPORT = code("""
csv_result["next"].to_csv("conformalts_next_step.csv", index=False)
csv_result["replay"].to_csv("conformalts_replay.csv", index=False)
try:
    from google.colab import files
    files.download("conformalts_next_step.csv")
except ImportError:
    print("Saved conformalts_next_step.csv and conformalts_replay.csv in the working directory.")
""")

RESEARCH_END = md("## 6. Using these results in the report\n\nCopy the saved tables and figures from the cells above. Quote only numbers produced by this notebook, report the across-origin spread, and describe what each method does under each shift without claiming statistical significance.")


def build():
    cells = [HEADER, SETUP, LIB_MD, code(embedded_source()), LOAD_MD, LOAD, RUN_MD, RUN, TABLES_MD, TABLES, SENS,
             PLOTS_MD, PLOT_RESID, PLOT_TRADE, PLOT_ROLL, PLOT_ALPHA, REPRO, RESEARCH_END, CSV_MD, CSV, CSV_EXPORT]
    notebook = {"cells": cells, "metadata": {"colab": {"provenance": []},
                "kernelspec": {"display_name": "Python 3", "name": "python3"},
                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (ROOT / "ConformalTS_Colab.ipynb").write_text(json.dumps(notebook, indent=1))


if __name__ == "__main__":
    build()
    print("Wrote ConformalTS_Colab.ipynb")
