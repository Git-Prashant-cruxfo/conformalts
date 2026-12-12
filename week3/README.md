# Week 3: Adaptive Conformal Inference and Distribution Shift

[Previous: Week 2](../week2/README.md) | [Project home](../README.md) | [Next: Week 4](../week4/README.md) | [All weeks index](../RESOURCES.md)

> **Collaborative phase begins after the individual midterm.** Mentors first verify one reference ETTh1 baseline from
> the canonical pipeline and resolve discrepancies. Only then do the ten mentees begin this shared Week 3 work.

**Research objective:** Understand how Adaptive Conformal Inference (ACI) adapts online without future-target leakage,
evaluate Gaussian, Split Conformal and ACI under controlled level and scale shifts on ETTh1, and interpret post-shift
coverage, width inflation, excess misses and recovery time honestly.

**Time budget:** ~8 hours for core videos, assigned paper sections, running the full ETTh1 shift grid + gamma sensitivity
runs, interpreting trade-offs and asynchronous peer discussion (plus ~1.5 hours optional supplementary reading).

---

> **Submission status:** no separate formal report this week. Week 3 results feed the final report in Week 4.
> The mid-term deliverables from Week 2 are already submitted.

**Notebook sections this week:** Sections 2-5 on ETTh1 with `DATA_KEYS = ["etth1"]`,
`RUN_MODE = "full_research"` and `VIEW = "all"` (all in the Section 1 cell). The Section 2 grid runs all five
scenarios and all methods together.
See the [notebook run guide](https://colab.research.google.com/github/Git-Prashant-cruxfo/conformalts/blob/master/ConformalTS_Colab.ipynb).

## Learning objectives

By the end of Week 3, every mentee should be able to explain:

1. Why static calibration radii (Gaussian and Split Conformal) fail to adapt when the test distribution shifts.
2. The intuition and exact update equation of Adaptive Conformal Inference (ACI).
3. What the step size `gamma` controls and why `gamma` must be predeclared rather than tuned on test results.
4. Why ConformalTS bounds `alpha_t` to `[1/(n_cal + 1), n_cal/(n_cal + 1)]` and tracks `boundary_rate`.
5. Why interval prediction at time `t` must occur *before* observing `y_t`, and state updating *after* observing `y_t`.
6. How controlled level and scale shifts are injected using training-only statistics.
7. How rolling coverage, post-shift coverage deficit, width-inflation ratio, cumulative excess misses and recovery time are
   computed and where recovery time is only a coarse diagnostic.
8. When ACI buys coverage with wider intervals—and when it fails to help or barely differs from Split Conformal.

---

## Teaching guide

### 1. Why static intervals struggle and how ACI adapts

Both Gaussian and Split Conformal compute a **fixed** radius from the calibration block before the test stream begins. If
the test data suddenly becomes noisier (a **scale shift**) or jumps sharply enough to increase residual errors, a fixed
radius keeps missing more than `alpha = 10%` of the time.

**Adaptive Conformal Inference** (Gibbs & Candes, 2021) keeps the calibration conformity scores `s_(1) <= ... <= s_(n_cal)`
fixed in our primary comparison, and instead adjusts a time-varying miscoverage target `alpha_t` online:

```text
1. Before seeing y_t:  build interval using radius = conformal_radius(scores, alpha_t)
2. Reveal actual y_t:  miss_t = 0 if (lower_t <= y_t <= upper_t) else 1
3. Update state:       alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - miss_t), alpha_min, alpha_max)
```

* When a **miss** occurs (`miss_t = 1`), `alpha_target - 1 = 0.10 - 1 = -0.90 < 0`, so `alpha_{t+1}` **decreases** (requesting
  a higher confidence level `1 - alpha_{t+1}` and a **wider** interval on future steps).
* When a point is **covered** (`miss_t = 0`), `alpha_target - 0 = +0.10 > 0`, so `alpha_{t+1}` **increases** slightly
  (gradually narrowing the interval).

### 2. Step size `gamma` and bounded `alpha_t`

* **Role of `gamma`:** larger `gamma` reacts faster to misses under shifts, at the cost of noisier interval widths; smaller
  `gamma` is smoother but adapts more slowly. ConformalTS predeclares `gamma = 0.01` as primary and `(0.005, 0.02)` as
  sensitivity checks in `src/conformalts/config.py`. **Never pick `gamma` based on test-set performance.**
* **Bounded practical implementation:** in `src/conformalts/conformal.py: AdaptiveConformalPredictor`, `alpha_t` is projected
  onto `[1/(n_cal + 1), n_cal/(n_cal + 1)]` so `conformal_rank(n_cal, alpha_t)` always lies in `[1, n_cal]` (never returning
  `+inf` during adaptation). The **boundary-hit rate** (`boundary_rate`) records how often clipping activates. Because we clip
  `alpha_t`, no unconditional finite-horizon or clipped-update guarantee is claimed, and ACI never guarantees coverage at
  every single time step—only adaptive long-run tracking when scores stay within range.

### 3. Strictly causal ordering (no future leakage)

In `AdaptiveConformalPredictor`, calling `predict(y_pred)` twice without `update(y)` raises `RuntimeError`. At step `t`,
interval `[lower_t, upper_t]` depends **only** on past outcomes `y_0, ..., y_{t-1}` and `yhat_t`.

### 4. Controlled distribution-shift experiments

Starting halfway through each test stream (`CHANGE_POINT_FRACTION = 0.5`), `src/conformalts/experiments.py: apply_shift`
injects four synthetic stress tests on a copy of the test stream using **training-only** statistics (`train_mean`, `train_std`):

* **Level shifts:** `y' = y + 0.5 * train_std` and `y' = y + 1.0 * train_std`.
* **Scale shifts:** `y' = train_mean + k * (y - train_mean)` for `k` in `{1.5, 2.0}`.

Important qualifiers:
1. These are **controlled synthetic stress tests**, not evidence that exact step jumps or multipliers happen naturally in
   power grids.
2. Each shifted value enters future lag features *only after* its own forecast and interval have been recorded. Notice that
   after a one-time level jump, a lag-1 forecaster quickly sees the new level in `y_{t-1}` and catches up—so level shifts may
   barely hurt LightGBM beyond the first step, whereas scale shifts increase volatility permanently!

### 5. Shift evaluation metrics and recovery-time caveat

In `src/conformalts/metrics.py` and `docs/metrics.md`:

* **Pre / post-shift coverage and width:** empirical coverage and mean width before vs. after `change_point`.
* **Post-shift coverage deficit:** `(1 - alpha) - post_coverage` (positive = under-coverage).
* **Width-inflation ratio:** `post_width / pre_width` (shows how much wider intervals grow after the shift).
* **Cumulative excess misses:** `sum_{t >= cp} (miss_t - alpha)` (net extra misses relative to a 10% miss budget).
* **Recovery time:** starting at `change_point`, find the first step where trailing one-day rolling coverage leaves the
  predeclared `RECOVERY_BAND = (0.85, 0.95)`, then count steps from `change_point` until rolling coverage re-enters
  `[0.85, 0.95]` (`0` if it never leaves; `"did not recover"` / `None` if it never returns). **Caveat:** with `window = 24`
  on ETTh1, coverage moves in discrete steps of `1/24 ≈ 0.0417`, so only `21/24 (0.875)` and `22/24 (0.917)` lie inside
  `[0.85, 0.95]`. Treat `recovery_time` as a coarse descriptive diagnostic, never a guarantee.

---

## Week 3 resources (follow in order)

### Videos

| Order | Video (direct link) | Speaker / channel | Full runtime | Watch | Why it is included | Priority |
|---:|---|---|---:|---|---|---|
| 1 | [An introduction to conformal prediction and distribution-free inference](https://www.youtube.com/watch?v=s7NPuCgQtfs) | Rina Foygel Barber (`Centre International de Rencontres Mathématiques`) | 56:45 | Full video (~38m at 1.5×); focus especially on the second half for online conformal prediction | Research-level explanation of split conformal, weighted/non-exchangeable extensions and online inference | Core |
| 2 | [Conformal Prediction: uncertainty quantification to humanise models](https://www.youtube.com/watch?v=EJVD-jU1A44) | Vincenzo Ventriglia, PyCon DE & PyData 2025 (`PyData`) | 30:08 | 3:48–6:17; 14:34–23:15 (~11m) | Conformal calibration in a time-series context and practical discussion of guarantees | Core |
| 3 | [Uncertainty quantification: How much can you trust your machine learning model?](https://www.youtube.com/watch?v=sKGtZyVyMM0) | Mojtaba Farmanbar, PyData Amsterdam 2024 (`PyData`) | 31:24 | 10:16–24:06 (~14m) | Clear practical walkthrough reinforcing split-conformal mechanics | Supplementary |
| 4 | [Adaptive Prediction Intervals](https://www.youtube.com/watch?v=t56zcfj51aU) | Andro Sabashvili, PyData Paris 2024 (`PyData`) | 32:32 | 1:50–7:15; 18:20–27:24 (~14m) | Surveys adaptive/local interval methods as related context (alternatives are not implemented here) | Supplementary |

### Papers

| Order | Paper | Authors / venue / ID | Direct PDF | Read | What to extract for ConformalTS | Priority |
|---:|---|---|---|---|---|---|
| 1 | Adaptive Conformal Inference Under Distribution Shift | Isaac Gibbs and Emmanuel Candès, *NeurIPS*, 2021 (`arXiv:2106.00170`) | [Direct PDF](https://arxiv.org/pdf/2106.00170) | Sections 1–3 | Primary paper for ACI: the update rule, `gamma` trade-off, and why long-run average coverage does not guarantee step-by-step coverage | Core |
| 2 | Adaptive Conformal Predictions for Time Series | Maxime Zaffran, Olivier Feron, Yannig Goude, Julie Josse and Aymeric Dieuleveut, *ICML*, 2022 (`PMLR 162`) | [Direct PDF](https://proceedings.mlr.press/v162/zaffran22a/zaffran22a.pdf) | Introduction, method overview, electricity experiments | Time-series behaviour of ACI on electricity series (AgACI is related work only; not implemented) | Core |
| 3 | Conformal Inference for Online Prediction with Arbitrary Distribution Shifts | Isaac Gibbs and Emmanuel Candès, *JMLR*, 25(162), 2024 | [Direct PDF](https://jmlr.org/papers/volume25/22-1218/22-1218.pdf) | Sections 1–3 | Context on dynamic step-size adaptation as related future work | Supplementary |
| 4 | Conformal Prediction Beyond Exchangeability | Rina Foygel Barber, Emmanuel J. Candès, Aaditya Ramdas and Ryan J. Tibshirani, *Annals of Statistics*, 51(2), 2023 (`arXiv:2202.13415`) | [Direct PDF](https://arxiv.org/pdf/2202.13415) | Introduction and distribution-shift sections | Principled language for what can and cannot be claimed under non-exchangeability | Supplementary |

---

## Step-by-step project activities

1. **Inspect `AdaptiveConformalPredictor` and `apply_shift`:** read lines 107–189 of `src/conformalts/conformal.py` and lines
   20–38 of `src/conformalts/experiments.py` to trace causal ordering and training-only shift scaling.
2. **Run the full ETTh1 shift grid:** in a fresh runtime, set `DATA_KEYS = ["etth1"]`,
   `RUN_MODE = "full_research"` and `VIEW = "all"`, then run Sections 2–5 of `ConformalTS_Colab.ipynb` across all
   5 scenarios (`natural`, `level +0.5`, `level +1.0`, `scale x1.5`, `scale x2.0`) and all 3 rolling origins.
3. **Inspect primary vs. sensitivity `gamma` tables:** examine `gamma = 0.01` alongside `0.005` and `0.02`, including
   `boundary_rate`.
4. **Inspect the plots:** examine the coverage-vs-width scatter, rolling-coverage curves (`PLOT_ROLL`), and `alpha_t` paths
   (`PLOT_ALPHA`) for both `scale` (`x2.0`) and `level` (`+1.0`) at origin 0.
5. **Interpret honestly:** identify (a) why level shifts affect lag-1 LightGBM differently from scale shifts, (b) whether ACI
   improves post-shift coverage by inflating width, and (c) cases where ACI hits the clipping boundary or barely differs from
   Split Conformal. Do not treat ACI as an automatic winner.
6. **Log the run:** add exact table notes and the commit hash to
   [docs/experiment_log.md](../docs/experiment_log.md), or submit a research observation for mentor review.

---

## Optional discussion with the team

Everything is asynchronous and nothing here is a required submission. Use the WhatsApp group for ordinary discussion,
and GitHub Issues for durable observations or tracked work. Suggested temporary pairs for interpretation:

* **Pair A:** mathematical derivation and plain-English explanation of `alpha_{t+1}` and `boundary_rate`.
* **Pair B:** causal ordering audit (predict-before-update + post-scoring lag feedback under shifts).
* **Pair C:** level-shift results (`+0.5` and `+1.0` SD) vs. lag-1 LightGBM adaptation.
* **Pair D:** scale-shift results (`x1.5` and `x2.0`): post-shift coverage deficit, width inflation, excess misses and `recovery_time`.
* **Pair E:** `gamma` sensitivity (`0.005`, `0.01`, `0.02`) and when clipping or fixed scores limit ACI.

Useful contributions: one concrete finding from the ETTh1 shift tables or plots, one failure mode or limitation of ACI, and a constructive reply to a teammate's interpretation.

---

## Completion guidance (self-check; no separate report)

- [ ] Watched Core Videos 1–2 and read assigned sections of Gibbs & Candes (2021) and Zaffran et al. (2022).
- [ ] Executed the full 5-scenario ETTh1 grid (3 origins, primary + sensitivity `gamma`) in `ConformalTS_Colab.ipynb`.
- [ ] Saved and checked `results/` CSVs and logged the run in [docs/experiment_log.md](../docs/experiment_log.md).
- [ ] Inspected rolling-coverage and `alpha_t` plots around the change point for both level and scale shifts.
- [ ] Shared an evidence-based interpretation (including a limitation) in the WhatsApp group and reviewed a peer's
  contribution.

## Self-assessment

1. Why does a miss (`miss_t = 1`) decrease `alpha_t` rather than increase it?
2. What happens in `AdaptiveConformalPredictor` if `alpha_t` hits `1 / (n_cal + 1)` repeatedly during an extreme shift?
3. Why does a lag-1 LightGBM model often recover faster from a step **level** shift than from a persistent **scale** shift?
4. Why can `recovery_time` jump erratically when `window = 24`, and why should we never tune `gamma` after viewing test metrics?
