# Week 4: Cross-domain evaluation and research output

[Previous: Week 3](../week3/README.md) | [Project home](../README.md)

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

**Papers**
1. Barber, Candes, Ramdas and Tibshirani, *Conformal Prediction Beyond Exchangeability*
   ([arXiv 2202.13415](https://arxiv.org/abs/2202.13415)). Read the introduction and the first sections for the limits
   and the cost of non-exchangeability.
2. Candanedo, Feldheim and Deramaix (2017), *Data Driven Prediction Models of Energy Use of Appliances in a Low-Energy
   House*, [doi:10.1016/j.enbuild.2017.01.083](https://doi.org/10.1016/j.enbuild.2017.01.083), for the dataset description.

**Videos (search links; pick the best match)**
1. [Conformal prediction for time series](https://www.youtube.com/results?search_query=conformal+prediction+time+series+talk)
2. [How to write a machine learning research paper](https://www.youtube.com/results?search_query=how+to+write+a+machine+learning+research+paper+structure)
3. [Reproducible research in Python](https://www.youtube.com/results?search_query=reproducible+data+science+project+python)
