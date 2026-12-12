# Week 4: Cross-Dataset Evaluation, Robustness and Research Reporting

[Previous: Week 3](../week3/README.md) | [Project home](../README.md) | [All weeks index](../RESOURCES.md)

**Research objective:** Test whether the ETTh1 findings hold on a second, structurally different domain (UCI Appliances Energy
Prediction), validate the CSV-upload workflow, verify full reproducibility, and co-author the final well-researched report
PDF alongside the executable `ConformalTS_Colab.ipynb` notebook.

**Time budget:** ~8–9 hours for core videos, assigned paper sections, running the Appliances benchmark, testing CSV upload
mode, verifying reproducibility and collaboratively drafting/fact-checking the final report (plus ~1.5 hours optional
supplementary material).

---

> **Submission status:** the two final deliverables are due at the end of Week 4 (team submission):
> 1. One well-researched report PDF.
> 2. The final executable `ConformalTS_Colab.ipynb` containing research mode and CSV-upload mode.

**Notebook sections this week:** Sections 1-7 with `DATA_KEYS = ["etth1", "appliances"]`,
`RUN_MODE = "full_research"` and `VIEW = "all"` (all in the Section 1 cell). See the
[notebook run guide](https://colab.research.google.com/github/Git-Prashant-cruxfo/conformalts/blob/master/ConformalTS_Colab.ipynb).

## Learning objectives

By the end of Week 4, every mentee should be able to explain:

1. Why cross-dataset validation is required before drawing general conclusions from ETTh1.
2. Key domain and statistical differences between ETTh1 (hourly transformer oil temperature) and UCI Appliances (10-minute
   household appliance energy consumption, spiky and nonnegative).
3. Why the Appliances benchmark keeps the same predeclared univariate protocol and ignores exogenous weather/room columns.
4. Why the mean-centered scale shift on nonnegative `Appliances` (Wh) data is a mathematical stress test that can yield
   negative perturbed values below `mean_train`.
5. How to interpret across-origin variability, `gamma` sensitivity, and why `N_ORIGINS = 3` does not support statistical
   significance claims.
6. How the CSV-upload workflow selects cadence-aware lags, performs past-only validation/replay and produces one next-step
   forecast with all three intervals.
7. How to audit a research report so every number, figure, formula and limitation matches the logged code and outputs.

---

## Teaching guide

### 1. Why a second dataset matters: ETTh1 vs. UCI Appliances

A single series can mislead us. ETTh1 measures **industrial transformer oil temperature** (`OT`, °C, hourly, smooth thermal
dynamics, `CC BY-ND 4.0`). **UCI Appliances Energy Prediction** (`energydata_complete.csv`, `CC BY 4.0`) measures **household
appliance energy consumption** (`Appliances`, Wh, every `10 minutes`, `19,735` rows)—a very different application setting that
is naturally **nonnegative, spiky and right-skewed**.

To make the comparison fair and faithful to the fixed scope:

* **Univariate only:** although the raw UCI dataset contains indoor temperature, humidity and weather columns, ConformalTS
  uses *only* `date` and `Appliances`.
* **Predeclared protocol:** `train = 9,000`, `val = 750` (model selection) + `750` (bias estimation), `cal = 1,500`,
  `test = 3,000`, `seasonal_period = 144` (1 day), `lags = (1, 2, 6, 12, 36, 72, 144, 1008)`, `window = 144` (1 day),
  across 3 rolling origins and the exact same 5 scenarios and `gamma` values (`src/conformalts/config.py`).
* **Scale-shift realism caveat:** because `apply_shift` scales deviations around `mean_train` (`mean_train + k(y - mean_train)`),
  `Appliances` observations below `mean_train` can become negative under `k in {1.5, 2.0}`. Report this transparently as a
  synthetic mathematical variance-scaling stress test rather than a physically realistic household consumption profile.

### 2. Interpreting robustness, variation and limits

* **Across-origin spread:** keep per-origin rows alongside means and standard deviations. Differences smaller than the
  across-origin SD are unresolved—three rolling origins do not justify formal significance tests or p-values.
* **Gamma sensitivity:** compare `0.005`, `0.01`, and `0.02` on Appliances to see whether higher spike variance pushes
  `alpha_t` into the clipping bounds (`boundary_rate`).
* **Reproducibility:** LightGBM uses `deterministic=True`, `random_state=42` and `n_jobs=1`; `ConformalTS_Colab.ipynb` is
  checked via `python tools/build_notebook.py --check`.

### 3. CSV upload workflow (`src/conformalts/csv_mode.py`)

In Section 7 of `ConformalTS_Colab.ipynb`, users can upload **one** regular-frequency univariate CSV (`>= 200` rows):

* **Strict validation (`data.py`):** rejects missing/identical columns, unparseable timestamps, non-numeric or infinite
  targets, duplicates, irregular/gappy grids, and missing targets by default (offering optional past-only `missing="ffill"`).
* **Cadence-aware lags (`default_lags`):** chooses short and seasonal lags matching the sampling step, dropping any lag `L`
  that lacks `3 * L` training points or leaves fewer than `30` supervised rows.
* **Chronological replay:** splits history `60%` train / `10%` bias / `15%` calibration / `15%` historical replay, replays
  ACI step-by-step (predict before reveal, update after), and outputs the next-observation forecast with Gaussian, Split
  Conformal and ACI intervals (`conformalts_next_step.csv` and `conformalts_replay.csv`).

#### Standard CSV upload test

All mentees use the same public dataset so that the activity has a common, reproducible test file:

1. Open the [UCI Appliances Energy Prediction dataset page](https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction)
   and download `energydata_complete.csv`.
2. Keep the original file unchanged. In Section 7, upload the original `energydata_complete.csv`.
3. Select `date` as the timestamp column and `Appliances` as the numeric target column.
4. Leave the frequency field blank so the notebook infers the 10-minute sampling frequency.
5. Select the default option to reject missing values, then run the upload workflow.
6. Check that the notebook reports 19,735 observations and produces `conformalts_next_step.csv` and
   `conformalts_replay.csv`.

#### Invalid CSV test

Make a second copy of `energydata_complete.csv` and keep only the header row and the first 150 data rows. Do not edit
the original file. Upload this shortened copy in Section 7 and verify that the notebook rejects it because it contains
fewer than 200 observations.

After completing this common test, you may optionally try another regular-frequency series of your choice. It must
have a timestamp column, a numeric target column and at least 200 observations.

### 4. Writing the final well-researched report

Write responsibly and concisely:

* Report only numbers produced by logged runs of `ConformalTS_Colab.ipynb` (`results/` CSVs and Section 4 plots).
* Explain *why* methods behave differently across ETTh1 and Appliances (e.g., skewness/spikes breaking Gaussian normality vs.
  smooth thermal autocorrelation vs. ACI width inflation).
* Never invent citations, results, or theoretical guarantees that fail under non-exchangeability or clipped `alpha_t`.
* **Exact final deliverables (two only):**
  1. One **well-researched report PDF**, covering: abstract & research question, related work,
     datasets, mathematical methodology, experimental protocol, results & visualisations, cross-dataset comparison,
     distribution-shift analysis, limitations & conclusion, and references.
  2. **`ConformalTS_Colab.ipynb`**: executable top-to-bottom Colab notebook with both research mode and CSV-upload mode.
  *(No separate website, dashboard, Streamlit app, presentation or slide deck.)*

---

## Week 4 resources (follow in order)

### Videos

| Order | Video (direct link) | Speaker / channel | Full runtime | Watch | Why it is included | Priority |
|---:|---|---|---:|---|---|---|
| 1 | [How to Write a Great Research Paper](https://www.youtube.com/watch?v=MXIXkVMbUuA) | Simon Peyton Jones, PLMW @ ICFP 2023 (`ACM SIGPLAN`) | 71:18 | 8:01–38:24; 46:51–1:00:30 (~44m at 1×; ~29m at 1.5×) | Structuring a research contribution, evidence and readable technical prose | Core |
| 2 | [How To Write Papers So People Can Read Them](https://www.youtube.com/watch?v=XpgJ31GKPWI) | Derek Dreyer, PLMW @ ICFP 2020 (`ACM SIGPLAN`) | 47:35 | Full video (~32m at 1.5×) | Concrete habits for clear paragraphs, honest framing and avoiding over-claiming | Core |
| 3 | [Testing with Pytest for Data Science](https://www.youtube.com/watch?v=dY1nNtDTruE) | Ravin Kumar, PyData LA 2018 (`PyData`) | 88:08 | 34:57–1:12:38 (~38m at 1×; ~25m at 1.5×) | Why tests verify data-science invariants and leakage boundaries | Core |
| 4 | [Data Validation for Data Science](https://www.youtube.com/watch?v=FuUE6an5bXI) | Natan Mish, PyData London 2022 (`PyData`) | 84:03 | 7:23–16:00; 47:05–1:00:00 (~22m) | Schema and data-quality validation practices reflected in `data.py` and CSV mode | Supplementary |
| 5 | [Transforming a Jupyter Notebook into a Reproducible Pipeline for ML Experiments](https://www.youtube.com/watch?v=2JRc7ZUGz2s) | Rob de Wit, PyCon US 2023 (`PyCon US`) | 26:05 | Full video (~18m at 1.5×) | Keeping tested Python modules (`src/`) and generated notebooks (`build_notebook.py`) in sync | Supplementary |

### Papers

| Order | Paper | Authors / venue / ID | Direct PDF | Read | What to extract for ConformalTS | Priority |
|---:|---|---|---|---|---|---|
| 1 | Improving Reproducibility in Machine Learning Research | Joelle Pineau et al., *JMLR*, 22, 2021 | [Direct PDF](https://www.jmlr.org/papers/volume22/20-303/20-303.pdf) | Introduction and ML Reproducibility Checklist | Checklist items for reporting splits, random seeds, computing details, limitations and code availability | Core |
| 2 | Data Driven Prediction Models of Energy Use of Appliances in a Low-Energy House | Luis M. Candanedo, Véronique Feldheim and Dominique Deramaix, *Energy and Buildings*, 140, 2017 (`doi:10.1016/j.enbuild.2017.01.083`) | [Direct PDF](https://docnum.umons.ac.be/Access/WebOpenAccess/GetDocument.aspx?Filename=1-s2.0-S0378778816308970-main.pdf&GuidTicket=de06e4fe-1fe3-4ad8-9002-bb16a8a122e2) *(note: UMONS SSL check failed in automated scripts; open in browser or use [UCI dataset page](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction))* | Dataset and data-description sections | Origin, 10-minute sampling and physical meaning of `Appliances` (Wh) | Core |
| 3 | Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting | Haoyi Zhou et al., *AAAI*, 2021 (`arXiv:2012.07436`) | [Direct PDF](https://arxiv.org/pdf/2012.07436) | ETT dataset section only (skip Transformer architecture) | Context for the ETTh1 transformer-temperature benchmark | Supplementary |

---

## Step-by-step project activities

1. **Run both benchmarks end to end:** in `ConformalTS_Colab.ipynb`, set `DATA_KEYS = ["etth1", "appliances"]`,
   `RUN_MODE = "full_research"` and run Sections
   1–4 in a fresh Colab runtime (`Runtime > Run all`). Log the run in [docs/experiment_log.md](../docs/experiment_log.md).
2. **Cross-dataset comparison:** compare ETTh1 and Appliances tables (MAE/RMSE, coverage, width, interval score, pre/post
   shift coverage, `width_inflation`, `excess_misses`, `recovery_time`, `boundary_rate`, and `gamma` sensitivity).
3. **Test CSV-upload mode (Section 7):** test with at least one valid regular CSV (`>= 200` rows) and at least one invalid
   CSV (missing values, irregular timestamps, or `< 200` rows) to confirm clear rejection messages, `missing="ffill"`, replay
   coverage, and exported `conformalts_next_step.csv` / `conformalts_replay.csv`.
4. **Notebook & test QA:** confirm `python -m pytest` and `python tools/build_notebook.py --check` pass cleanly (mentees do
   *not* commit `ConformalTS_Colab.ipynb`; mentors regenerate it if any code bug was fixed before merge).
5. **Co-author & fact-check the PDF report:** draft sections in rotating pairs, cross-check every table number and
   figure against `results/` CSVs, verify citations and mathematical caveats, and review peers' sections for unsupported claims.

---

## Team work on the report (asynchronous)

Split report drafting and verification across 5 rotating pairs (no permanent silos—everyone reads and fact-checks the full
report):

Use the WhatsApp group for ordinary coordination and discussion. Use GitHub Issues for durable observations or tracked
work, and Pull Requests for focused report edits.

* **Pair A:** Abstract, Research Question, Related Work, and Conclusion/Limitations.
* **Pair B:** Datasets (`ETTh1` vs. `Appliances`, licences, domain contrast) and Mathematical Methodology.
* **Pair C:** Experimental Protocol, ETTh1 & Appliances Results tables, and Q-Q / residual diagnostics.
* **Pair D:** Distribution-Shift Analysis, `gamma` sensitivity, cross-dataset synthesis and figures.
* **Pair E:** CSV-upload QA, Colab top-to-bottom reproducibility check, and final number/citation audit across the full PDF.

---

## Completion guidance and submission checklist

- [ ] Watched Core Videos 1–3 and read assigned sections of Pineau et al. (2021) and Candanedo et al. (2017).
- [ ] Completed the full Appliances benchmark across all 3 origins, 5 scenarios and `gamma` sensitivity checks.
- [ ] Downloaded `energydata_complete.csv` from the UCI source and completed the valid upload with `date`,
  `Appliances`, inferred 10-minute frequency and missing-value rejection enabled.
- [ ] Created a header-plus-150-row copy, verified that Section 7 rejects it for fewer than 200 observations, and kept
  the original CSV unchanged.
- [ ] Verified the valid upload produced `conformalts_next_step.csv` and `conformalts_replay.csv`.
- [ ] Verified fresh Colab `Runtime > Run all` and logged the final run in [docs/experiment_log.md](../docs/experiment_log.md).
- [ ] Verified every number, equation, plot, licence note and citation in the well-researched report PDF.

## Self-assessment

1. Why can Gaussian residual intervals struggle more on `Appliances` than on `ETTh1`, even before any synthetic shift?
2. Why does the repository report `Appliances` scale shifts with an explicit synthetic-perturbation caveat?
3. If `ConformalTS_Colab.ipynb` works on `etth1` but a user uploads a 150-row daily CSV to CSV mode, what happens and why?
4. Look at two tables in your report: do the means, across-origin SDs, `alpha` value and `gamma` settings match `results/` and
   `src/conformalts/config.py`?
