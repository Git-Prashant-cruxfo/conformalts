"""Build ConformalTS_Colab.ipynb from the tested modules in src/conformalts.

The notebook is standalone (it does not need this repository): the module source is
embedded in one cell so the notebook and the tests always run the same code.
Run:  python tools/build_notebook.py          (regenerate)
      python tools/build_notebook.py --check  (fail if the notebook is out of date)
"""

import json
import pathlib
import re
import sys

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

All three methods share one LightGBM forecaster, the same untouched conformal-calibration block and the same test
timestamps. Forecast bias is estimated on a separate, earlier block and frozen before calibration scores are
computed. Nominal coverage is 90%. Everything here is an *empirical measurement*, not a guarantee: split
conformal's finite-sample guarantee needs exchangeability of calibration and future scores, which temporal
dependence and distribution shifts can violate. ACI is a bounded practical implementation.

The notebook has two modes. **Research mode** (sections 1 to 6) reproduces the report's tables and plots.
**CSV upload mode** (section 7) gives a one-step-ahead forecast for your own series.
Run it top to bottom in a fresh Colab session (Runtime > Run all).
""")

SETUP = code("""
%pip -q install lightgbm scikit-learn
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

W1_DEMO_MD = md("""
### 0b. Week 1 introductory exercise (synthetic teaching demo)

Optional standalone warm-up for Week 1 (does **not** affect the main benchmark experiments below).
Compare Split Conformal Prediction (`90%` nominal coverage, using a separate earlier bias block and an untouched
calibration block) on an **exchangeable** synthetic series versus an **autocorrelated + shifted** synthetic series.
""")

W1_DEMO = code("""
def _run_week1_demo(seed=42):
    rng = np.random.default_rng(seed)
    n_bias, n_cal, n_test = 200, 300, 500
    n_total = n_bias + n_cal + n_test

    # Case 1: Exchangeable i.i.d. residuals around a zero forecast baseline
    y_exch = 10.0 + rng.normal(0.0, 1.0, size=n_total)
    yhat_exch = np.full(n_total, 10.0)

    # Case 2: Autocorrelated AR(1) residuals + abrupt +1.5 shift halfway through test
    eps = rng.normal(0.0, 0.6, size=n_total)
    ar_err = np.empty(n_total)
    ar_err[0] = eps[0]
    for i in range(1, n_total):
        ar_err[i] = 0.85 * ar_err[i - 1] + eps[i]
    y_dep = 10.0 + ar_err
    y_dep[n_bias + n_cal + n_test // 2:] += 1.5
    yhat_dep = np.full(n_total, 10.0)

    rows = []
    for label, y, yhat in [("exchangeable_iid", y_exch, yhat_exch), ("autocorrelated_shifted", y_dep, yhat_dep)]:
        e = y - yhat
        b = estimate_bias(e[:n_bias])
        cal_e = e[n_bias:n_bias + n_cal]
        test_y = y[n_bias + n_cal:]
        test_yhat = yhat[n_bias + n_cal:]
        lo, hi = split_conformal(cal_e, b, test_yhat, ALPHA)
        rows.append({
            "synthetic_case": label,
            "frozen_bias": round(b, 3),
            "empirical_coverage": round(metrics.coverage(test_y, lo, hi), 3),
            "mean_width": round(metrics.mean_width(lo, hi), 3),
            "interval_score": round(metrics.interval_score(test_y, lo, hi, ALPHA), 3),
        })
    return pd.DataFrame(rows)

display(_run_week1_demo())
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
            print("Upload exactly one CSV file for", DATASETS[key].name)
            _, content = select_single_upload(files.upload())
            return load_dataset(key, source=io.BytesIO(content))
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

For each dataset: three chronological rolling origins. Each origin has training, model-selection, bias-estimation,
conformal-calibration and test blocks. The configured validation block is divided in half: its first half selects
LightGBM `n_estimators`; its second half estimates forecast bias. That bias is frozen before scores are computed
on the separate calibration block. Five scenarios: natural holdout, level shift (+0.5 and +1.0 training SD), and
scale shift (x1.5 and x2.0 deviations from the training mean). Shifts start halfway through the test stream and
use training-only statistics. ACI uses gamma = 0.01 (primary) with 0.005 and 0.02 as pre-declared sensitivity checks.
""")

RUN = code("""
results = {}
for key, s in series.items():
    spec = DATASETS[key]
    origins = rolling_origins(len(s), spec.train_size, spec.val_size, spec.cal_size, spec.test_size, N_ORIGINS)
    print(spec.name)
    for o in origins:
        bounds = {k: (s.index[o[k][0]], s.index[o[k][1] - 1]) for k in ("train", "val", "bias", "cal", "test")}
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

Upload **one** CSV file with one timestamp column and one numeric target column, sampled at a regular frequency
(at least 200 observations). The workflow
1. validates the columns, timestamps, sampling frequency, missing values and minimum history, and tells you
   why a file is rejected;
2. splits the history chronologically into training, bias estimation, untouched calibration and historical online replay;
3. fits LightGBM on the training block only, estimates forecast bias on the separate bias block, then freezes
   it before calibration; lags are chosen from your sampling frequency and training history (unsupported seasonal lags are dropped);
4. replays the history one step at a time: each ACI interval is built before its target is revealed, and ACI is
   updated only afterwards;
5. returns a forecast with Gaussian, Split Conformal and ACI intervals for the next observation;
6. lets you download the result as CSV.

**Read this.** ACI needs actual outcomes to update. A single next-step interval does not guarantee coverage for an
arbitrary series, and intervals further ahead are not produced because their outcomes would not yet be known.
Missing values are rejected by default; the selector below also offers past-only forward fill. The separate bias
block prevents calibration observations from estimating their own centring value; it does not remove temporal
dependence or distribution shift, so empirical coverage must still be measured.
""")

CSV_UPLOAD = code("""
# Step 1: upload exactly one CSV file in Colab, or set CSV_PATH to a file when running elsewhere.
CSV_PATH = None
try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if CSV_PATH is not None:
    csv_name = CSV_PATH
    with open(CSV_PATH, "rb") as handle:
        csv_bytes = handle.read()
elif IN_COLAB:
    csv_name, csv_bytes = select_single_upload(files.upload())   # more than one file is an error
else:
    raise SystemExit("Not running in Colab: set CSV_PATH to the path of your CSV file.")
print("Columns in", csv_name, ":", csv_columns(csv_bytes))
display(pd.read_csv(io.BytesIO(csv_bytes), nrows=5))
""")

CSV = code("""
# Step 2: select columns with the dropdowns; candidate defaults are inferred from the first 50 rows.
import ipywidgets as widgets
from IPython.display import clear_output, display

_preview = pd.read_csv(io.BytesIO(csv_bytes), nrows=50)
_available_columns = [str(c) for c in _preview.columns]
if not _available_columns:
    raise ValueError("The uploaded CSV has no columns.")

_timestamp_candidates = []
for _column in _available_columns:
    _parsed = pd.to_datetime(_preview[_column], errors="coerce")
    if _parsed.notna().mean() >= 0.8:
        _timestamp_candidates.append(_column)
_numeric_candidates = [
    _column for _column in _available_columns
    if pd.to_numeric(_preview[_column], errors="coerce").notna().sum() >= 2
]
if not _numeric_candidates:
    raise ValueError("No numeric target column was detected in the first 50 rows.")

timestamp_dropdown = widgets.Dropdown(
    options=_timestamp_candidates or _available_columns,
    value=(_timestamp_candidates or _available_columns)[0],
    description="Timestamp:",
    layout=widgets.Layout(width="520px"),
)
target_dropdown = widgets.Dropdown(
    options=_numeric_candidates,
    value=_numeric_candidates[0],
    description="Target:",
    layout=widgets.Layout(width="520px"),
)
frequency_input = widgets.Text(
    value="", description="Frequency:", placeholder="Leave blank to infer; e.g. 10min, h, D",
    layout=widgets.Layout(width="520px"),
)
missing_dropdown = widgets.Dropdown(
    options=[("Reject missing values (recommended)", "error"),
             ("Forward-fill from past values only", "ffill")],
    value="error", description="Missing:", layout=widgets.Layout(width="520px"),
)
lags_input = widgets.Text(
    value="", description="Custom lags:", placeholder="Leave blank for automatic; e.g. 1,2,24",
    layout=widgets.Layout(width="520px"),
)
run_button = widgets.Button(description="Validate data and run forecast", button_style="success", icon="play")
csv_output = widgets.Output()

def _run_uploaded_series(_button):
    global user_series, csv_result
    with csv_output:
        clear_output(wait=True)
        try:
            timestamp_column = timestamp_dropdown.value
            target_column = target_dropdown.value
            if timestamp_column == target_column:
                raise ValueError("Choose different timestamp and target columns.")
            frequency = frequency_input.value.strip() or None
            missing_policy = missing_dropdown.value
            custom_lags_text = lags_input.value.strip()
            custom_lags = None
            if custom_lags_text:
                try:
                    custom_lags = tuple(int(part.strip()) for part in custom_lags_text.split(","))
                except ValueError as error:
                    raise ValueError("Custom lags must be comma-separated positive integers, such as 1,2,24.") from error
            user_series = load_series(
                io.BytesIO(csv_bytes), timestamp_column, target_column, frequency,
                missing=missing_policy, min_obs=MIN_CSV_OBS,
            )
            print("Validated series:")
            display(pd.Series(describe_series(user_series)))
            csv_result = run_csv_workflow(user_series, lags=custom_lags)
            print("Lags used:", csv_result["lags"], "| dropped for lack of history:", csv_result["dropped_lags"])
            print("Frozen bias estimated on the separate bias block:", round(csv_result["bias"], 6))
            print("Coverage on the historical replay:", {k: round(v, 3) for k, v in csv_result["replay_coverage"].items()})
            print("ACI boundary rate:", round(csv_result["aci_boundary_rate"], 4))
            print("Next-observation forecast and intervals:")
            display(csv_result["next"].T)
            csv_result["next"].to_csv("conformalts_next_step.csv", index=False)
            csv_result["replay"].to_csv("conformalts_replay.csv", index=False)
            print("Saved conformalts_next_step.csv and conformalts_replay.csv.")
            if IN_COLAB:
                files.download("conformalts_next_step.csv")
                files.download("conformalts_replay.csv")
        except (DataQualityError, ValueError) as error:
            print("Your data or selection was rejected:", error)

run_button.on_click(_run_uploaded_series)
display(widgets.VBox([
    timestamp_dropdown, target_dropdown, frequency_input, missing_dropdown, lags_input, run_button, csv_output
]))
print("Choose the timestamp and numeric target columns, then click 'Validate data and run forecast'.")
""")

RESEARCH_END = md("## 6. Using these results in the report\n\nCopy the saved tables and figures from the cells above. Quote only numbers produced by this notebook, report the across-origin spread, and describe what each method does under each shift without claiming statistical significance.")


def notebook_text():
    cells = [HEADER, SETUP, LIB_MD, code(embedded_source()), W1_DEMO_MD, W1_DEMO, LOAD_MD, LOAD, RUN_MD, RUN,
             TABLES_MD, TABLES, SENS, PLOTS_MD, PLOT_RESID, PLOT_TRADE, PLOT_ROLL, PLOT_ALPHA, REPRO, RESEARCH_END,
             CSV_MD, CSV_UPLOAD, CSV]
    notebook = {"cells": cells, "metadata": {"colab": {"provenance": []},
                "kernelspec": {"display_name": "Python 3", "name": "python3"},
                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(notebook, indent=1)


def build():
    (ROOT / "ConformalTS_Colab.ipynb").write_text(notebook_text())


if __name__ == "__main__":
    if "--check" in sys.argv:
        current = (ROOT / "ConformalTS_Colab.ipynb").read_text()
        if current != notebook_text():
            sys.exit("ConformalTS_Colab.ipynb is out of date: run  python tools/build_notebook.py")
        print("ConformalTS_Colab.ipynb matches src/conformalts.")
    else:
        build()
        print("Wrote ConformalTS_Colab.ipynb")
