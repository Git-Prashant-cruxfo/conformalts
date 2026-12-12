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


def md(text, cid=None):
    return {"cell_type": "markdown", "id": cid or _cell_id(), "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text, cid=None):
    return {"cell_type": "code", "id": cid or _cell_id(), "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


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

RUN = code("""
results = {}
baseline_scenarios = (("natural", 0.0),)
selected_scenarios = baseline_scenarios if RUN_MODE == "week2_baseline" else None
selected_gammas = () if RUN_MODE == "week2_baseline" else None
for key, s in series.items():
    spec = DATASETS[key]
    origins = rolling_origins(len(s), spec.train_size, spec.val_size, spec.cal_size, spec.test_size, N_ORIGINS)
    print(spec.name)
    for o in origins:
        bounds = {k: (s.index[o[k][0]], s.index[o[k][1] - 1]) for k in ("train", "val", "bias", "cal", "test")}
        print(f"  origin {o['origin']}: " + " | ".join(
            f"{k} n={o[k][1]-o[k][0]} {bounds[k][0]:%Y-%m-%d} to {bounds[k][1]:%Y-%m-%d}" for k in bounds))
    results[key] = run_dataset(s.to_numpy(), spec, scenarios=selected_scenarios, gammas=selected_gammas)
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


HEADER = md("""
# ConformalTS: Reliable Time-Series Forecasting under Distribution Shift

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Git-Prashant-cruxfo/conformalts/blob/master/ConformalTS_Colab.ipynb)

A four-week research project with two phases (WiDS 6.0, UGAC Analytics Club, IIT Bombay). Weeks 1-2 are individual
baseline work; after the mentor-verified handoff, Weeks 3-4 are collaborative.

**Research question.** How do Gaussian residual intervals, Split Conformal Prediction and Adaptive Conformal
Inference (ACI) compare in coverage, interval efficiency and adaptation behaviour when time-series data has
temporal dependence and distribution shifts?

> **The implementation is already provided. You do not need to build the forecasting algorithms from scratch.
> Your responsibility is to understand the methods, run the supplied experiments, verify the outputs and interpret
> the results.**

### The three interval methods

All three use the same LightGBM forecasts, the same untouched calibration block and the same test timestamps.
Nominal coverage is 90% (`alpha = 0.10`).

| Method | How the interval radius is chosen | Main assumption |
|---|---|---|
| Gaussian residual interval | `1.645 x` standard deviation of the bias-corrected calibration residuals | Residuals are roughly normal and stable |
| Split Conformal Prediction | The `ceil((n+1)(1-alpha))`-th smallest absolute calibration score | Calibration and future scores are exchangeable |
| Adaptive Conformal Inference (ACI) | Fixed calibration scores, with the working level `alpha_t` updated after each observed outcome | None guaranteed here; a bounded practical implementation |

These are empirical measurements, not guarantees. Split Conformal's finite-sample guarantee needs exchangeability,
which temporal dependence and distribution shifts can violate.

### Datasets

| Dataset | Target | Frequency | Role |
|---|---|---|---|
| ETTh1 | `OT` (transformer oil temperature, degrees Celsius) | hourly | Primary dataset, used from Week 1 |
| UCI Appliances Energy Prediction | `Appliances` (Wh) | 10 minutes | Second dataset, used in Week 4 |

The notebook has two modes. **Research mode** (Sections 0 to 6) reproduces the report's tables and plots.
**CSV upload mode** (Section 7) gives a one-step-ahead forecast for your own series.

---

## How to use this notebook

1. Open the notebook in Google Colab (badge above).
2. **Use a temporary session.** Open the notebook in Colab and work in your own temporary copy or session. It is not
   submitted to GitHub.
3. Use the sections assigned for the current week (table below).
4. Run cells in their intended order, top to bottom.
5. Do not modify the embedded library code in Section 0.
6. Keep the public GitHub notebook unchanged; it is regenerated by the mentors from `src/conformalts/`.
7. Ask in the WhatsApp group whenever you meet an error or a confusing result. Use a GitHub Research Observation issue
   only when a durable, reviewed record is useful.

### Week-by-week run guide

| Week | Sections to use | Student objective |
|---|---|---|
| Week 1 | Setup, Library, 0b and Section 1 | Understand the research workflow and inspect ETTh1. **No submission.** |
| Week 2 | Sections 0-4, ETTh1 | Run `week2_baseline`; understand Gaussian and Split Conformal results and prepare an individual midterm. |
| Week 3 | Sections 2-5, ETTh1 | Set `full_research`; study ACI, level shifts, scale shifts, rolling coverage and gamma sensitivity. |
| Week 4 | Sections 1-7, both datasets | Use `full_research`; complete cross-dataset evaluation, test CSV mode and prepare the team final report. |

**Run controls (three variables, all in the Section 1 code cell).**

* `DATA_KEYS` chooses the datasets: `["etth1"]` for Weeks 1 to 3, `["etth1", "appliances"]` in Week 4.
* `RUN_MODE` selects what is executed: `"week2_baseline"` runs only the natural-holdout Gaussian and Split Conformal
  experiment, while `"full_research"` runs the complete scenario and ACI grid.
* `VIEW` controls presentation only. It does not change the experiment executed.

### Navigation

| Section | Content | Week |
|---|---|---|
| [Section 0](#scrollTo=sec0_library) | Environment and project library | 1 |
| [Section 0b](#scrollTo=sec0b_demo) | Introductory synthetic demonstration | 1 |
| [Section 1](#scrollTo=sec1_data) | Data loading and inspection | 1 |
| [Section 2](#scrollTo=sec2_design) | Experimental design and experiment grid | 2 |
| [Section 3](#scrollTo=sec3_tables) | Result tables | 2-3 |
| [Section 4](#scrollTo=sec4_plots) | Diagnostics and visualisations | 2-3 |
| [Section 5](#scrollTo=sec5_repro) | Reproducibility | 3-4 |
| [Section 6](#scrollTo=sec6_report) | Using results in the report | 2 and 4 |
| [Section 7](#scrollTo=sec7_csv) | CSV upload mode | 4 |
| [Code guide](#scrollTo=sec8_code) | Understanding and working with the provided code | any |
""", cid="header")

FLOW_MD = md("""
## Research workflow

Every number in this notebook comes from one chronological pipeline. Run the next cell to draw it. The drawing uses
no data; it shows the order of the blocks, not their sizes.
""", cid="workflow_md")

FLOW = code("""
import textwrap
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

def draw_workflow():
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.4); ax.axis("off")
    ax.set_title("ConformalTS workflow: chronological order, with bias and calibration kept separate", fontsize=12, pad=8)
    stages = ["Dataset", "Chronological splitting", "Point forecasting", "Bias estimation", "Calibration",
              "Interval construction", "Test evaluation", "Results and interpretation"]
    colours = ["#e8eef7", "#e8eef7", "#e8eef7", "#fde3c4", "#cfe9d3", "#e8eef7", "#d6e4f5", "#e8eef7"]
    width, gap = 1.3, 0.2
    for i, (label, colour) in enumerate(zip(stages, colours)):
        x = i * (width + gap)
        ax.add_patch(FancyBboxPatch((x, 5.0), width, 1.0, boxstyle="round,pad=0.02", fc=colour, ec="#444"))
        ax.text(x + width / 2, 5.5, textwrap.fill(label, 12, break_long_words=False), ha="center", va="center", fontsize=8)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + width + gap - 0.01, 5.5), xytext=(x + width + 0.01, 5.5),
                        arrowprops=dict(arrowstyle="->", color="#444"))
    blocks = [("Train", 2.4, "#e8eef7", "fit LightGBM"),
              ("Model selection", 2.1, "#e8eef7", "first half of the validation segment: choose n_estimators"),
              ("Bias estimation", 2.1, "#fde3c4", "second half of the validation segment: b = mean error, then FROZEN"),
              ("Calibration", 2.4, "#cfe9d3", "untouched block: scores |e - b|"),
              ("Test", 2.6, "#d6e4f5", "evaluation only")]
    x = 0.0
    ax.text(0, 4.35, "Block order within each rolling origin (not to scale):", fontsize=9, fontweight="bold")
    for name, w, colour, note in blocks:
        ax.add_patch(Rectangle((x, 3.2), w, 0.9, fc=colour, ec="#222", lw=1.4 if name in ("Bias estimation", "Calibration") else 0.8))
        ax.text(x + w / 2, 3.65, name, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, 2.85, textwrap.fill(note, 22, break_long_words=False), ha="center", va="top", fontsize=7.5)
        x += w
    ax.annotate("", xy=(11.6, 4.2), xytext=(0.0, 4.2), arrowprops=dict(arrowstyle="->", color="#444"))
    ax.text(0, 1.2, "\\n".join([
        "1. Bias is estimated on an earlier, separate block and frozen; calibration data never estimates its own centring value.",
        "2. Calibration scores are computed on a separate untouched block; Gaussian and Split Conformal radii are fixed before testing.",
        "3. Each test interval is built before its target is observed. ACI updates alpha_t only after the outcome is revealed.",
        "4. Test results are for evaluation only: never for model selection or tuning."]), fontsize=8.5, va="center")
    plt.show()

draw_workflow()
""", cid="workflow_code")

FLOW_NOTE = md("""
**Reading the diagram.** Time runs left to right. LightGBM is fitted on the train block only. The validation segment
is split in half: the first half picks `n_estimators` (100 or 300), the second half estimates the mean forecast error
`b`, which is then frozen. Calibration scores `|e - b|` come from a separate block that never influenced the model or
`b`. All three interval methods then use the same forecasts and the same test timestamps. The test block is only
scored; it is never used to choose settings.

Everything repeats at three chronological rolling origins, and the notebook reports each origin separately.
""", cid="workflow_note")

SETUP_MD = md("""
## Setup

Installs LightGBM and imports the standard scientific Python libraries. Takes about a minute in a fresh runtime.
""", cid="setup_md")

LIB_MD = md("""
## Section 0: Environment and project library

**What this cell contains.** One cell holding the tested project library: configuration (nominal level, `gamma`
values, shift sizes, lag sets and split sizes), data validation, the seasonal-naive and LightGBM forecasters, the
three interval methods, the metrics and the experiment grid, plus the CSV-upload workflow.

**Why it is supplied.** Running the same tested code removes setup errors and keeps every mentee's numbers comparable.
The configuration at the top was fixed before the final test results were inspected.

**Do not edit this cell.** It is generated from `src/conformalts/` by `tools/build_notebook.py`, so any edit here is
lost on regeneration and makes your results incomparable. If you find a genuine bug, see the
[code guide](#scrollTo=sec8_code) at the end of the notebook. Run the cell and move on; you do not need to read it
all.
""", cid="sec0_library")

W1_DEMO_MD = md("""
## Section 0b: Introductory synthetic demonstration

**Purpose.** See, on data where we control everything, why one conformal procedure can behave differently depending
on the data. It is standalone and does not affect the benchmark experiments below.

Both cases use the same Split Conformal procedure at 90% nominal coverage, with a separate earlier bias block and an
untouched calibration block:

* **Exchangeable:** independent, identically distributed observations. The finite-sample guarantee applies.
* **Autocorrelated and shifted:** an AR(1) series (each error depends on the previous one) with an abrupt `+1.5`
  level shift halfway through the test stream. Exchangeability is broken.

**What to inspect in the output table**

| Column | What to look at |
|---|---|
| `empirical_coverage` | Is it close to 0.90 in each case? Which case falls short? |
| `mean_width` | Widths are fixed by calibration, so a shifted test stream cannot make them adapt. |
| `frozen_bias` | The mean error from the separate bias block, estimated once and then frozen. |
| `interval_score` | Lower is better; misses are penalised in proportion to how far they miss. |

**Why the results differ.** Calibration scores describe the past. If the test period is dependent or shifted, those
scores no longer describe it, so the same radius gives a different coverage. The guarantee is about exchangeable
data, not about every time series.
""", cid="sec0b_demo")

LOAD_MD = md("""
## Section 1: Data loading and inspection

**ETTh1** records electricity transformer measurements every hour. We use one column, `OT`, the **transformer oil
temperature in degrees Celsius**. It is *not* electricity consumption; the six load columns in the file are ignored.
We study a single target so every method answers the same forecasting question and results stay comparable.

**What the loader checks.** The timestamp column parses, timestamps are strictly increasing with no duplicates and
a regular frequency, the target is numeric and finite, and there are no missing timestamps or values (missing data
is rejected unless you explicitly choose past-only forward fill). If a download fails, Colab asks you to upload the CSV by
hand.

**Run controls.** Set `DATA_KEYS = ["etth1"]` for Weeks 1 to 3 and add `"appliances"` in Week 4.
`RUN_MODE` selects what is executed: `"week2_baseline"` runs only the natural-holdout Gaussian and Split Conformal
experiment, while `"full_research"` runs the complete scenario and ACI grid. `VIEW` is display-only.
""", cid="sec1_data")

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

# ---- Run controls --------------------------------------------------------------------------------
DATA_KEYS = ["etth1"]                    # Week 2: ["etth1"] | Week 4: ["etth1", "appliances"]
RUN_MODE = "week2_baseline"              # "week2_baseline" | "full_research"
VIEW = "week2"                           # display-only: "week2" | "all"
# --------------------------------------------------------------------------------------------------
if RUN_MODE not in {"week2_baseline", "full_research"}:
    raise ValueError("RUN_MODE must be 'week2_baseline' or 'full_research'.")
series = {key: get_dataset(key) for key in DATA_KEYS}
summary = pd.DataFrame({key: describe_series(s) for key, s in series.items()}).T
display(summary)
for key, s in series.items():
    spec = DATASETS[key]
    print(f"{spec.name}: {len(s)} observations, target {spec.target_col} [{spec.units}]. {spec.description}")
fig, axes = plt.subplots(len(series), 1, figsize=(11, 3.4 * len(series)), squeeze=False)
for ax, (key, s) in zip(axes[:, 0], series.items()):
    spec = DATASETS[key]
    s.plot(ax=ax, lw=0.6, label=spec.target_col)
    ax.set_title(f"{spec.name}: full target series")
    ax.set_xlabel("Timestamp"); ax.set_ylabel(f"{spec.target_col} ({spec.units})"); ax.legend(loc="upper right")
plt.tight_layout(); plt.show()
""", cid="sec1_code")

LOAD_NOTE = md("""
### What to notice

* **Summary table:** the number of observations (ETTh1 should have 17,420), the first and last timestamp, the
  sampling frequency (`h`, hourly) and zero missing values or duplicate timestamps.
* **Target:** `OT` in degrees Celsius. Check the y-axis label.
* **Plot:** look for a yearly rhythm, a daily rhythm (zoom in mentally: 24 steps per day), slow level changes and any
  unusual spikes. Real series are not perfectly stable, which is why a calibration block from the past may not
  describe the future perfectly.

> **Week 1 stops here.** After inspecting ETTh1, stop. Do not run the experiment grid or the CSV-upload cells in
> Week 1. Nothing is submitted in Week 1.
""", cid="sec1_note")

RUN_MD = md("""
## Section 2: Experimental design

### Chronological rolling origins

Each dataset is evaluated at three chronological rolling origins. Each origin has five consecutive blocks:

`Train -> Model selection -> Bias estimation -> Calibration -> Test`

| Block | Used for |
|---|---|
| Train | Fitting LightGBM (past-only lag features). Also supplies the training mean and standard deviation used by shift scenarios. |
| Model selection | First half of the validation segment. Chooses LightGBM `n_estimators` (100 or 300). Nothing else is tuned. |
| Bias estimation | Second half of the validation segment. Estimates the mean forecast error `b`, then freezes it. |
| Calibration | Untouched block. Forecast errors minus the frozen `b` give the scores that set the interval radii. |
| Test | Evaluation only. Never used for model selection, hyperparameters or `gamma`. |

The bias and calibration blocks are kept apart so calibration residuals never estimate their own centring value.
Chronological order is essential: shuffling would let future information leak into training and calibration.

### Experiment execution modes

* `week2_baseline`: natural holdout only, Gaussian and Split Conformal only, all three ETTh1 origins, and no ACI or
  shift execution.
* `full_research`: all five scenarios, Gaussian, Split Conformal, primary ACI and predeclared gamma sensitivity checks.

The five predeclared scenarios used by `full_research` are:

| Scenario | Definition |
|---|---|
| Natural holdout | The unmodified test stream |
| Level shift +0.5 | `+0.5` training standard deviations added from the change point |
| Level shift +1.0 | `+1.0` training standard deviations added from the change point |
| Scale shift x1.5 | Deviations from the training mean multiplied by 1.5 from the change point |
| Scale shift x2.0 | Deviations from the training mean multiplied by 2.0 from the change point |

**Shifts are synthetic stress tests, not naturally observed events.** They are applied to the test stream only,
starting halfway through it, using training-only statistics. The cell below prints the configuration; the next cell
executes only the selected `RUN_MODE`.
""", cid="sec2_design")

DESIGN = code("""
print(f"Nominal coverage: {1 - ALPHA:.0%} (alpha = {ALPHA}) | rolling origins: {N_ORIGINS}")
print(f"ACI gamma: {GAMMA_PRIMARY} (primary); sensitivity checks: {GAMMA_SENSITIVITY}")
print(f"Level shifts (training SD units): {LEVEL_SHIFTS} | scale shifts (x): {SCALE_SHIFTS}")
design = pd.DataFrame({DATASETS[k].name: {
    "train size": DATASETS[k].train_size, "validation size (split in half: selection / bias)": DATASETS[k].val_size,
    "calibration size": DATASETS[k].cal_size, "test size": DATASETS[k].test_size,
    "lags (observations)": str(DATASETS[k].lags), "rolling-coverage window": DATASETS[k].window} for k in DATA_KEYS})
display(design)
""", cid="sec2_config")

RUN_NOTE = md("""
**Run the experiment grid (next cell).** It prints the date range of every block for every origin, then runs the
selected `RUN_MODE` and saves the result tables to `./results/` in the Colab session. Check that the blocks are in
chronological order and never overlap. Use a fresh runtime so nothing stale remains.
""", cid="sec2_run_md")

TABLES_MD = md("""
## Section 3: Result tables

| Quantity | Meaning | Better is |
|---|---|---|
| MAE, RMSE | Point-forecast error in the target's units (RMSE penalises large errors more) | Lower |
| Coverage | Fraction of test observations inside the interval; target 0.90 | Close to 0.90 |
| Mean width | Average interval length, in the target's units | Lower, if coverage is comparable |
| Winkler interval score | Width plus a penalty proportional to how far a miss falls outside | Lower |

Per-origin values are shown first, then the mean and standard deviation across the three origins.

**How to read the tables.**
1. Compare coverage with 0.90 *and* width together; neither alone is enough.
2. Compare differences with the across-origin spread (the `+/-` value). A difference smaller than the spread is unresolved.
3. Three origins do **not** support significance claims. Describe what you observed, not what is proven.

When `RUN_MODE = "week2_baseline"`, the tables contain only natural-holdout Gaussian and Split Conformal rows.
`VIEW` only controls presentation.
""", cid="sec3_tables")

PER_ORIGIN = code("""
nat = interval_df[(interval_df["scenario"] == "natural") & interval_df["method"].isin(["gaussian", "split_conformal"])]
print("Per-origin interval metrics (natural holdout):")
display(nat[["dataset", "origin", "method", "coverage", "mean_width", "interval_score"]].round(3).reset_index(drop=True))
print("Per-origin point-forecast metrics (natural holdout):")
display(point_df[point_df["scenario"] == "natural"][["dataset", "origin", "forecaster", "mae", "rmse"]].round(3).reset_index(drop=True))
print("Validation selection of n_estimators (model-selection block only):")
display(selection_df)
""", cid="sec3_per_origin")

TABLES = code("""
natural_only = RUN_MODE == "week2_baseline"
point_view = point_df[point_df["scenario"] == "natural"] if natural_only else point_df
point_summary = point_view.groupby(["dataset", "scenario", "magnitude", "forecaster"])[["mae", "rmse"]].agg(["mean", "std"]).round(3)
print("Point forecasts: mean and std across origins")
display(point_summary)
if natural_only:
    cols = ["coverage", "mean_width", "interval_score"]
    primary = summary_df[(summary_df["scenario"] == "natural") & summary_df["method"].isin(["gaussian", "split_conformal"])]
else:
    cols = ["coverage", "mean_width", "interval_score", "post_coverage", "width_inflation", "post_coverage_deficit", "excess_misses"]
    primary = summary_df[~summary_df["method"].isin(["aci_gamma_0.005", "aci_gamma_0.02"])]
for key in series:
    print(DATASETS[key].name, "- interval metrics: mean +/- std across origins")
    part = primary[primary["dataset"] == key].set_index(["scenario", "magnitude", "method"])
    table = pd.DataFrame({c: part[f"{c}_mean"].round(3).astype(str) + " +/- " + part[f"{c}_std"].round(3).astype(str) for c in cols})
    if not natural_only:
        table["recovered (of 3)"] = part["n_recovered"]
        table["recovery_time_mean"] = part["recovery_time_mean"].round(1)
    display(table)
""", cid="sec3_summary")

SENS = code("""
if RUN_MODE == "week2_baseline":
    print("Gamma sensitivity belongs to the full research mode.")
else:
    sens = summary_df[summary_df["method"].str.startswith("aci_gamma_")]
    display(sens.pivot_table(index=["dataset", "scenario", "magnitude"], columns="method",
                             values=["post_coverage_mean", "mean_width_mean", "boundary_rate_mean"]).round(3))
""", cid="sec3_sens")

SENS_NOTE = md("""
**Gamma sensitivity (Week 3).** `gamma` controls how fast ACI changes `alpha_t`. The three values (0.005, 0.01, 0.02)
were declared in advance; compare post-shift coverage, width and `boundary_rate` (how often `alpha_t` sits at its
clipping limit). Never choose `gamma` by looking at test results.
""", cid="sec3_sens_note")

PLOTS_MD = md("""
## Section 4: Diagnostics and visualisations

Method names are spelled out in every legend: **Gaussian**, **Split Conformal** and **ACI** (with its `gamma`).
All plots come from the experiment you just ran; nothing is drawn from example numbers.
When `RUN_MODE = "week2_baseline"` the shift-based plots (rolling coverage and ACI `alpha_t`) are skipped.

### 4.1 Residual histogram and normal curve

**What it is.** Calibration residuals after removing the frozen bias (`e - b`), with the normal curve a Gaussian
interval implicitly assumes (same mean 0 and the sample standard deviation).

**What to look for.** Bars close to the curve support the Gaussian assumption. A taller, narrower middle with fat
tails (heavy tails), or one tail longer than the other (skewness), means the normal model misjudges extreme errors,
so Gaussian intervals can under- or over-cover. The printed skewness (0 for normal) and excess kurtosis (0 for normal)
summarise this.
""", cid="sec4_plots")

PLOT_RESID = code("""
def plot_residual_diagnostics():
    fig, axes = plt.subplots(len(series), 2, figsize=(11, 4 * len(series)), squeeze=False)
    rows = {}
    for row, key in zip(axes, series):
        spec = DATASETS[key]
        st = results[key][3][(0, "natural", 0.0)]
        r = st["cal_residuals"] - st["bias"]
        sd = r.std(ddof=1)
        z = (r - r.mean()) / sd
        rows[spec.name] = {"n": r.size, "skewness": round(float(np.mean(z ** 3)), 3), "excess_kurtosis": round(float(np.mean(z ** 4) - 3), 3)}
        row[0].hist(r, bins=50, density=True, alpha=0.7, label="Calibration residuals")
        grid = np.linspace(r.min(), r.max(), 200)
        row[0].plot(grid, np.exp(-0.5 * (grid / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), "r", label="Fitted normal curve")
        row[0].set_title(f"{spec.target_col}: calibration residuals vs normal curve (origin 0)")
        row[0].set_xlabel(f"Residual after bias removal, e - b ({spec.units})"); row[0].set_ylabel("Density"); row[0].legend()
        probs = (np.arange(1, r.size + 1) - 0.5) / r.size
        theory = np.array([NormalDist().inv_cdf(p) for p in probs]) * sd
        row[1].plot(theory, np.sort(r), ".", ms=3, label="Sorted residuals")
        row[1].plot(theory, theory, "r", label="Perfect normal fit (diagonal)")
        row[1].set_title(f"{spec.target_col}: normal Q-Q plot (origin 0)")
        row[1].set_xlabel(f"Theoretical normal quantiles ({spec.units})"); row[1].set_ylabel(f"Observed residual quantiles ({spec.units})"); row[1].legend()
    plt.tight_layout(); plt.show()
    display(pd.DataFrame(rows).T)

plot_residual_diagnostics()
""", cid="sec4_resid")

QQ_NOTE = md("""
### 4.2 Normal Q-Q plot (right-hand panel above)

**What it is.** Each point compares an observed residual quantile with the quantile a normal distribution would give.

**What to look for.** Points hugging the red diagonal mean the residuals look normal. An S-shape (left end below the
line, right end above) means heavy tails. A bend on one side only means skewness. Systematic curvature signals that
the Gaussian assumption is doubtful. It does not prove a Gaussian interval fails, but it explains why one might.
""", cid="sec4_qq_note")

TRADE_MD = md("""
### 4.3 Coverage versus interval width

**What it is.** One point per method and scenario, averaged across origins. The dashed line is the 90% nominal target.

**What to look for.** Points near the line are well calibrated. Coverage alone is not sufficient: a very wide
interval covers almost everything and is useless. When coverage is comparable, the narrower interval is more
efficient. Below the line a method under-covers; above it, it over-covers (often with wider intervals). Marker shape
shows the scenario type and the small text shows the shift size.
""", cid="sec4_trade_md")

PLOT_TRADE = code("""
def plot_coverage_vs_width():
    from matplotlib.lines import Line2D
    names = {"gaussian": "Gaussian", "split_conformal": "Split Conformal"}
    colours = {"gaussian": "tab:orange", "split_conformal": "tab:green"}
    if RUN_MODE == "full_research":
        names["aci_gamma_0.01"] = "ACI (gamma = 0.01)"
        colours["aci_gamma_0.01"] = "tab:purple"
    shapes = {"natural": "o", "level": "s", "scale": "^"}
    fig, axes = plt.subplots(1, len(series), figsize=(7 * len(series), 5), squeeze=False)
    for ax, key in zip(axes[0], series):
        spec = DATASETS[key]
        part = primary[primary["dataset"] == key]
        for method, label in names.items():
            for _, r in part[part["method"] == method].iterrows():
                ax.scatter(r["mean_width_mean"], r["coverage_mean"], marker=shapes[r["scenario"]], s=70, color=colours[method], alpha=0.85)
                if r["scenario"] != "natural":
                    ax.annotate(("+" if r["scenario"] == "level" else "x") + f"{r['magnitude']:g}", (r["mean_width_mean"], r["coverage_mean"]),
                                fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.axhline(0.9, color="k", ls="--", lw=0.8)
        ax.set_title(f"{spec.target_col}: coverage vs interval width (mean over 3 origins)")
        ax.set_xlabel(f"Mean interval width ({spec.units})"); ax.set_ylabel("Empirical coverage on test stream")
        handles = [Line2D([], [], marker="o", ls="", color=colours[m], label=names[m]) for m in names]
        handles += [Line2D([], [], marker=shapes[k], ls="", color="grey", label=f"{k} scenario") for k in shapes]
        handles.append(Line2D([], [], ls="--", color="k", label="Nominal 90% target"))
        ax.legend(handles=handles, fontsize=8, loc="best")
    plt.tight_layout(); plt.show()

plot_coverage_vs_width()
""", cid="sec4_trade")

ROLL_MD = md("""
### 4.4 Rolling coverage and interval width around the shift point

**What it is.** For one origin and one shift scenario (change `shift_case` in the cell to inspect another): the series
with forecasts and the ACI interval (top), rolling coverage (middle) and interval width (bottom). The red dotted line
marks the change point, halfway through the test stream.

**Rolling-coverage window.** Coverage is computed over the most recent one day of observations (24 for hourly ETTh1,
144 for 10-minute Appliances). The first `window - 1` values are undefined (NaN) because a full window does not yet
exist, so the curves start slightly late. The green band is the 85 to 95% recovery band; the dashed line is 90%.

**What to look for.** Does rolling coverage fall after the red line? Which method returns to the band, and how fast?
Wider intervals help only while they restore coverage; intervals that stay wide after coverage has recovered, or that
grow far beyond what is needed, show poor efficiency. A static method (Gaussian, Split Conformal) cannot widen by itself.
""", cid="sec4_roll_md")

PLOT_ROLL = code("""
shift_case = ("scale", 2.0)   # change to ("level", 1.0) etc. to inspect other conditions
STEP_NAMES = {"h": "1 step = 1 hour", "10min": "1 step = 10 minutes"}

def plot_rolling_and_width():
    names = [("gaussian", "Gaussian", "tab:orange", "--"), ("split_conformal", "Split Conformal", "tab:green", "-."),
             ("aci_gamma_0.01", "ACI (gamma = 0.01)", "tab:purple", "-")]
    for key, s in series.items():
        spec = DATASETS[key]
        st = results[key][3][(0, shift_case[0], shift_case[1])]
        cp = int(CHANGE_POINT_FRACTION * len(st["y"]))
        fig, (a, b, c) = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
        t = np.arange(len(st["y"]))
        for name, label, colour, ls in names:
            lo, hi = st["intervals"][name]
            b.plot(t, rolling_coverage(st["y"], lo, hi, spec.window), label=label, color=colour, ls=ls)
            c.plot(t, hi - lo, label=label, color=colour, ls=ls)
        a.plot(t, st["y"], lw=0.7, color="k", label="Observed (shifted) value")
        a.plot(t, st["yhat"], lw=0.7, color="tab:blue", label="LightGBM forecast")
        lo, hi = st["intervals"]["aci_gamma_0.01"]
        a.fill_between(t, lo, hi, alpha=0.2, color="tab:purple", label="ACI 90% interval")
        for ax in (a, b, c):
            ax.axvline(cp, color="r", ls=":", label="Shift starts" if ax is a else None)
        b.axhline(0.9, color="k", ls="--", lw=0.8, label="Nominal 90%")
        b.axhspan(*RECOVERY_BAND, alpha=0.1, color="g", label="85-95% recovery band")
        size = f"x{shift_case[1]:g}" if shift_case[0] == "scale" else f"+{shift_case[1]:g} training SD"
        a.set_title(f"{spec.target_col}: {shift_case[0]} shift {size}, origin 0 (synthetic stress test)")
        a.set_ylabel(f"{spec.target_col} ({spec.units})"); a.legend(ncol=2, fontsize=8)
        b.set_ylabel(f"Rolling coverage ({spec.window}-observation window)"); b.set_ylim(0, 1.02); b.legend(ncol=2, fontsize=8)
        c.set_ylabel(f"Interval width ({spec.units})"); c.legend(fontsize=8)
        c.set_xlabel(f"Test step ({STEP_NAMES.get(spec.frequency, spec.frequency)})")
        plt.tight_layout(); plt.show()

if RUN_MODE == "week2_baseline":
    print("Shift plots belong to full research mode.")
else:
    plot_rolling_and_width()
""", cid="sec4_roll")

ALPHA_MD = md("""
### 4.5 ACI `alpha_t` trajectory

**What `alpha_t` is.** ACI's working miscoverage level. It starts at the nominal `alpha = 0.10`. After each observed
outcome it changes by `alpha_{t+1} = alpha_t + gamma (alpha - miss_t)`, where `miss_t` is 1 if the interval missed and 0
if it covered. A miss lowers `alpha_t`, so the next interval gets wider; a run of hits slowly raises `alpha_t`, so
intervals narrow again. It is clipped to `[1/(n+1), n/(n+1)]`.

**What to look for.** After the red line a shift causes misses, so `alpha_t` should fall. A larger `gamma` reacts
faster but moves more noisily. A path pinned at its lower limit means ACI is saturated: it cannot widen further.
""", cid="sec4_alpha_md")

PLOT_ALPHA = code("""
def plot_alpha_paths():
    styles = [("aci_gamma_0.005", "gamma = 0.005", ":"), ("aci_gamma_0.01", "gamma = 0.01 (primary)", "-"), ("aci_gamma_0.02", "gamma = 0.02", "--")]
    for key in series:
        spec = DATASETS[key]
        st = results[key][3][(0, shift_case[0], shift_case[1])]
        plt.figure(figsize=(10, 3.6))
        for name, label, ls in styles:
            plt.plot(st["alpha_paths"][name], ls=ls, label=label)
        plt.axhline(ALPHA, color="k", lw=0.8, label="Target alpha = 0.10")
        plt.axvline(int(CHANGE_POINT_FRACTION * len(st["y"])), color="r", ls=":", label="Shift starts")
        plt.title(f"{spec.target_col}: ACI working level alpha_t under {shift_case[0]} shift {shift_case[1]:g}, origin 0")
        plt.xlabel(f"Test step ({STEP_NAMES.get(spec.frequency, spec.frequency)})"); plt.ylabel("alpha_t (lower = wider intervals)")
        plt.legend(fontsize=8); plt.tight_layout(); plt.show()

if RUN_MODE == "week2_baseline":
    print("ACI belongs to full research mode.")
else:
    plot_alpha_paths()
""", cid="sec4_alpha")

REPRO = md("""
## Section 5: Reproducibility

* **Fixed seeds and deterministic settings.** LightGBM uses `random_state = 42`, `deterministic = True` and a single
  thread, so reruns match exactly on the same library versions.
* **Rolling origins.** Origins are chronological and deterministic; there is no random splitting.
* **Experiment log.** Record each run you report (date, commit or notebook version, configuration, result) in
  `docs/experiment_log.md` in the repository.
* **Saved tables.** Per-origin metrics, the across-origin summary and the model-selection results are written to
  `./results/` in the Colab session. Download them before the session ends.
* **How to rerun.** Use a fresh runtime (Runtime > Restart session, then Run all in order).
* **Every number in a report must come from notebook output.** If you cannot point to the cell that produced it, do
  not report it.
* The `recovery_time` diagnostic (see `metrics.recovery_time`) counts observations from the shift until trailing
  one-day coverage leaves and returns to the 85 to 95% band (0 if it never leaves, not reported if it never
  returns). It is descriptive, not a guarantee.
""", cid="sec5_repro")

RESEARCH_END = md("""
## Section 6: Using results in the research report

1. Copy tables from the cells above (right-click a displayed table or download the CSVs from `./results/`). Save
   figures by right-clicking the plot.
2. **Every reported number must match the actual experiment output.** Do not round differently across the text, tables
   and figures, and do not add values by hand.
3. Report per-origin values together with mean and standard deviation across origins.
4. Describe what each method did; do not claim statistical significance from three origins and do not claim a method
   wins universally.

**Midterm (end of Week 2), individual submission.** In a fresh runtime set `DATA_KEYS = ["etth1"]`,
`RUN_MODE = "week2_baseline"` and `VIEW = "week2"`, run Sections 0-4, keep your actual outputs and write your own
report. Keep your executed notebook as a personal submission; do not upload it to the public repository.
""", cid="sec6_report")

CSV_MD = md("""
## Section 7: CSV upload mode

Forecast the next observation from a regular-frequency time series with Gaussian, Split Conformal and ACI intervals.

**Common test dataset.** All mentees use the same public file so that no one needs to search for an arbitrary dataset.
Download `energydata_complete.csv` from the
[UCI Appliances Energy Prediction dataset page](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction).
Keep the original file unchanged.

**Valid upload.**
1. Upload the original `energydata_complete.csv`.
2. Select `date` as the timestamp column and `Appliances` as the numeric target column.
3. Leave the frequency field blank so the notebook infers the 10-minute sampling frequency.
4. Select the default option to reject missing values.
5. Confirm that the notebook reports 19,735 observations and creates `conformalts_next_step.csv` and
   `conformalts_replay.csv`.

**Invalid upload.** Make a copy of the original file and keep only the header and first 150 data rows. Upload that
shortened copy and verify that the notebook rejects it because it has fewer than 200 observations. Do not edit the
original file.

**Accepted input.** One CSV with one timestamp column and one numeric target column, at least 200 observations,
sampled at a **regular frequency**. Select the columns with the dropdowns; leave the frequency blank to infer it.

After completing the common test, you may optionally try another regular-frequency series of your choice, provided it
has a timestamp column, a numeric target column and at least 200 observations.

**Missing values.** Rejected by default with a clear message. The selector also offers past-only forward fill (it never
uses a later value).

**What happens.**
1. The file is validated (columns, timestamps, frequency, missing values, history length); rejection reasons are shown.
2. History is split chronologically into train, bias estimation, untouched calibration and a historical replay block.
3. LightGBM is fitted on the training block only; bias is estimated on the separate bias block and frozen. Lags are
   chosen from your sampling frequency and history; unsupported seasonal lags are dropped.
4. **Historical replay:** the history is replayed one step at a time. Each ACI interval is built before its target is
   revealed, and ACI updates only afterwards. Replay coverage tells you how the method behaved on *your* past data.
5. **Next-step forecast:** one interval per method for the next observation.
6. **Downloaded outputs:** `conformalts_next_step.csv` and `conformalts_replay.csv`.

**Limitations.** A single next-step interval does **not** guarantee coverage for an arbitrary future series, and
intervals further ahead are not produced because their outcomes are not yet known. The separate bias block avoids
calibration data estimating its own centring value; it does not remove temporal dependence or distribution shift,
so judge the method by the replay coverage, not by the nominal level.
""", cid="sec7_csv")

CODE_GUIDE = md("""
## Understanding and Working with the Provided Code

The whole implementation is embedded in the Section 0 cell, but it is maintained as ordinary modules:

`src/conformalts/  ->  tools/build_notebook.py  ->  ConformalTS_Colab.ipynb`

The builder concatenates the tested modules into the notebook so it runs in Colab without this repository. The
notebook is the delivery format; **the source modules are canonical.**

| File | Purpose |
|---|---|
| `config.py` | Predeclared experiment settings (alpha, gamma values, shift sizes, LightGBM settings) and the dataset definitions (`DatasetSpec` for ETTh1 and UCI Appliances) |
| `data.py` | Loading and validating a series, chronological splitting and `rolling_origins` |
| `datasets.py` | Downloading and loading ETTh1 and UCI Appliances (`load_dataset`) |
| `models.py` | Seasonal-naive and LightGBM forecasting with past-only lag features |
| `conformal.py` | Gaussian, Split Conformal and ACI interval construction |
| `metrics.py` | Coverage, width, Winkler interval score, rolling coverage and shift diagnostics |
| `experiments.py` | Shared forecasting streams, shift scenarios and the experiment grid (`run_dataset`, `summarize`) |
| `csv_mode.py` | Validated CSV upload, lag choice and next-step forecasting |
| `tools/build_notebook.py` | Regenerates the notebook from the maintained source modules |
| `tests/` | Automated checks for functionality, leakage and methodology |

**Do not edit the large embedded cell as your normal workflow.** If you find a genuine bug, report it in the shared
chat with a minimal example. A proposed fix belongs in the relevant `src/conformalts/` module, with a test, and is
reviewed by the mentors, who also regenerate the notebook.

### What you are expected to do with the code

1. Run the notebook as assigned and understand the purpose of the important functions.
2. Inspect inputs and outputs, and check data alignment and chronological order.
3. Verify that model features do not use future information (every lag is at least 1).
4. Interpret the metrics and graphs, and identify questionable results or methodological limitations.
5. Report bugs, suggest improvements and help review the shared report.

AI tools may help explain code, debug errors and suggest targeted changes. Do not blindly copy AI-generated code or
accept fabricated interpretations; you must be able to explain any change you propose.

### Possible future improvements

These are suggestions, not compulsory coding assignments. You are not required to invent an algorithm.

* Additional diagnostic visualisations, clearer plot labels or reporting tables.
* Better CSV validation or error messages; robustness checks for missing data and unusual frequencies.
* Additional chronological evaluation windows.
* Alternative lag configurations as separately labelled **exploratory** experiments.
* Additional forecasting baselines as future work; alternative calibration approaches as future research directions.

**Rules.** Discuss a change with a mentor before changing the core research pipeline. Do not tune hyperparameters on
the test set. Do not replace the predeclared primary results with exploratory ones. Do not silently alter nominal
coverage, `gamma`, shift sizes, dataset definitions or model configuration. Keep any approved exploratory experiment
clearly separate from primary results. Every genuine source-code change needs an explanation and appropriate tests.
""", cid="sec8_code")


def notebook_text():
    cells = [HEADER, FLOW_MD, FLOW, FLOW_NOTE, SETUP_MD, SETUP, LIB_MD, code(embedded_source(), cid="library_code"),
             W1_DEMO_MD, W1_DEMO, LOAD_MD, LOAD, LOAD_NOTE, RUN_MD, DESIGN, RUN_NOTE, RUN,
             TABLES_MD, PER_ORIGIN, TABLES, SENS_NOTE, SENS, PLOTS_MD, PLOT_RESID, QQ_NOTE, TRADE_MD, PLOT_TRADE,
             ROLL_MD, PLOT_ROLL, ALPHA_MD, PLOT_ALPHA, REPRO, RESEARCH_END, CSV_MD, CSV_UPLOAD, CSV, CODE_GUIDE]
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
