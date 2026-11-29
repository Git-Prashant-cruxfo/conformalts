# Week 4: Evaluation and research interpretation

[Previous: Week 3](../week3/README.md) | [Project home](../README.md) | [Week 4 papers and videos](../RESOURCES.md#week-4-evaluation-and-research-interpretation)

**Goal:** finish the cross-dataset study and deliver the two final artifacts.

**Tasks (shared; owners rotate)**
- [ ] Complete the UCI Appliances benchmark (`Appliances`, 10-minute, daily period 144): same protocol, same scenarios,
  same pre-declared settings. Do not use the other columns as predictors.
- [ ] Robustness checks: gamma sensitivity, per-origin variation, and whether the ETTh1 conclusions hold on Appliances.
- [ ] Produce the figures and tables for the report (coverage versus width, rolling coverage around the shift, alpha_t
  paths, residual diagnostics) from the notebook only.
- [ ] Finish and test the CSV-upload mode: validation, chronological split, historical replay for ACI, one-step
  forecast with Gaussian, Split Conformal and ACI intervals, and CSV export.
- [ ] Verify reproducibility: run the notebook top to bottom in a fresh Colab session; `python -m pytest` passes.
- [ ] Write the report together, then review it for claims the data does not support.

**Final deliverables (exactly two)**
1. A **6-8 page research report PDF** (excluding references): abstract and research question, related work, datasets,
   mathematical methodology, experimental protocol, results and visualisations, cross-dataset comparison,
   distribution-shift analysis, limitations and conclusion, references.
2. **`ConformalTS_Colab.ipynb`**: one complete executable notebook with research mode and CSV-upload mode.

No website, Streamlit app, dashboard, slides or other extras.
