# Resources

This is the single catalogue of project readings and recorded videos. Weekly plans link here so that titles, links and reading instructions stay in one place. All material is self-paced; videos are recordings, not live sessions. The video titles, channels, runtimes and chapter ranges were checked against the linked video records / conference catalogues when this list was prepared. You can recheck current link responses and YouTube metadata with `python tools/check_resource_links.py`; scripted YouTube checks may be throttled, so a failed automated request is not by itself proof that a video is unavailable.

**How to use the videos:** Each week has 4–5 direct video links. Start with items labelled **Core**; supplementary items are optional. Long conference recordings are acceptable: the timestamp ranges identify the sections relevant to this project, so students do not need to watch unrelated sections. Use 1.5× or 1.75× playback where comfortable; use 2× only if comprehension remains good. Runtimes are the full recording length, while the “Watch” column identifies the assigned portion.

**How to use the papers:** Every paper link below opens the paper PDF directly, not a search page or an abstract-only result. Read the assigned sections/pages, not necessarily the whole paper. These are research readings; students should extract assumptions, method, evaluation design and limitations rather than copy results.

Free forecasting reference: Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed., <https://otexts.com/fpp3/>.

## Week 1: Statistical foundations and conformal prediction

Probability, quantiles, residuals, prediction intervals, exchangeability, split conformal prediction, and the minimum time-series concepts required for the project. No prior time-series forecasting experience is assumed. Plan: [week1/README.md](week1/README.md).

### Videos

| # | Video (direct link) | Speaker / channel | Full runtime | Watch | Why it is included | Priority |
|---|---|---|---:|---|---|---|
| 1 | [Time Series Analysis with StatsModels](https://www.youtube.com/watch?v=foMbacbuAQk) | Allen Downey, PyData Global 2024 | 1h 30m | 0:00–28:35; 50:11–1:00:53; 1:11:47–1:23:00 | Trend, seasonality, decomposition, train/test thinking and lag-based forecasting; watch the selected sections only | Core |
| 2 | [An introduction to conformal prediction](https://www.youtube.com/watch?v=QFtdTyIWrz8) | Inge van den Ende, PyLadies Amsterdam | 1h 37m | 9:35–54:31 | Introduces conformal prediction and walks through creating a calibration set and choosing a confidence level; skip the later CQR sections | Core |
| 3 | [Quantiles and Percentiles, Clearly Explained!!!](https://www.youtube.com/watch?v=IFKQLDmRK0Y) | Josh Starmer, StatQuest | 6m 30s | Full video | Quantiles are the basis of the interval-radius calculation | Supplementary |
| 4 | [StatQuest: Quantile-Quantile Plots (QQ plots), Clearly Explained](https://www.youtube.com/watch?v=okjYjClSjOg) | Josh Starmer, StatQuest | 6m 56s | Full video | Helps interpret the Gaussian residual diagnostic in Week 2 | Supplementary |

### Papers

| Paper | Authors / publication | Direct paper PDF | Read | Why it matters | Priority |
|---|---|---|---|---|---|
| A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification | Anastasios N. Angelopoulos and Stephen Bates, *Foundations and Trends in Machine Learning*, 16(4), 2023 | [Direct PDF](https://people.eecs.berkeley.edu/~angelopoulos/publications/downloads/gentle_intro_conformal_dfuq.pdf) | Sections 1–3, focusing on the split-conformal construction, regression and the finite-sample rank | Main conceptual reference for the implemented Split Conformal interval | Core |
| A Tutorial on Conformal Prediction | Glenn Shafer and Vladimir Vovk, *Journal of Machine Learning Research*, 9, 2008 | [Direct PDF](https://www.jmlr.org/papers/volume9/shafer08a/shafer08a.pdf) | Sections 1–2 | Explains exchangeability and why conformal coverage depends on it | Core |
| Distribution-Free Predictive Inference for Regression | Jing Lei, Max G'Sell, Alessandro Rinaldo, Ryan J. Tibshirani and Larry Wasserman, *JASA*, 113(523), 2018 | [Direct PDF](https://arxiv.org/pdf/1604.04173) | Sections 1–3.1 | Formal regression setting and split-conformal prediction intervals | Supplementary |

## Week 2: Forecasting and calibration

Seasonal-naive forecasting, lag features, LightGBM, Gaussian residual intervals, Split Conformal Prediction, chronological evaluation and interval metrics. This week produces the preliminary results for the mid-term report. Plan: [week2/README.md](week2/README.md). Forecasting reference: *Forecasting: Principles and Practice*, Sections 5.2, 5.5 and 5.8–5.9.

### Videos

| # | Video (direct link) | Speaker / channel | Full runtime | Watch | Why it is included | Priority |
|---|---|---|---:|---|---|---|
| 1 | [Feature Engineering for Time Series Forecasting](https://www.youtube.com/watch?v=9QtL7m3YS9I) | Kishan Manani, PyData London 2022 | 43m | 4:12–20:56; 26:20–34:41 | Converting a time series to lag/window features and avoiding leakage | Core |
| 2 | [Unlocking the Power of Gradient-Boosted Trees (using LightGBM)](https://www.youtube.com/watch?v=qGsHlvE8KZM) | Pedro Tabacof, PyData London 2022 | 37m | Full video | LightGBM's tree-based modelling, missing-value handling and practical capabilities | Core |
| 3 | [Quantifying Uncertainty in Time Series Forecasting](https://www.youtube.com/watch?v=Bj1U-Rrxk48) | Max Mergenthaler and Fede Garza, PyData Seattle / Nixtla | 37m | Full video | Forecast uncertainty and prediction intervals in time-series settings; critically check the assumptions behind its coverage claims | Core |
| 4 | [Backtesting and error metrics for modern time series forecasting](https://www.youtube.com/watch?v=dSTXd8Hx728) | Kishan Manani, PyData London 2024 | 33m | 4:18–18:22; 20:33–24:08 | Chronological backtesting, choosing evaluation settings and metric limitations | Core |
| 5 | [Understanding, Generating, and Evaluating Prediction Intervals](https://www.youtube.com/watch?v=QT3SsD1kTj8) | Bryan Shalloway, posit::conf 2024 | 19m | 7:50–14:49 | Short supplementary overview of interval evaluation and conformal intervals; CQR itself is not part of this project | Supplementary |

### Papers

| Paper | Authors / publication | Direct paper PDF | Read | Why it matters | Priority |
|---|---|---|---|---|---|
| Another Look at Measures of Forecast Accuracy | Rob J. Hyndman and Anne B. Koehler, *International Journal of Forecasting*, 22(4), 2006 | [Direct PDF](https://robjhyndman.com/papers/mase.pdf) | Sections 1–3 | Context for forecast accuracy metrics and why naive benchmarks matter | Core |
| LightGBM: A Highly Efficient Gradient Boosting Decision Tree | Guolin Ke et al., NeurIPS 2017 | [Direct PDF](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) | Sections 1–2; skim the method details | Reference for the point forecaster used in the shared pipeline | Core |
| Strictly Proper Scoring Rules, Prediction, and Estimation | Tilmann Gneiting and Adrian E. Raftery, *JASA*, 102(477), 2007 | [Direct PDF](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) | Introduction and the discussion of interval forecasts / scoring rules | Statistical background for evaluating interval quality beyond coverage alone | Supplementary |
| Conformal Prediction Under Covariate Shift | Ryan J. Tibshirani, Rina Foygel Barber, Emmanuel J. Candès and Aaditya Ramdas, NeurIPS 2019 | [Direct PDF](https://arxiv.org/pdf/1904.06019) | Introduction and Section 2 | Explains why distribution shift changes the standard conformal setting; related work, not an implemented method | Supplementary |

## Week 3: Adaptive conformal inference and distribution shift

Online one-step prediction, the ACI update, controlled level/scale shifts, rolling coverage and the width–coverage trade-off. Plan: [week3/README.md](week3/README.md).

### Videos

| # | Video (direct link) | Speaker / channel | Full runtime | Watch | Why it is included | Priority |
|---|---|---|---:|---|---|---|
| 1 | [An introduction to conformal prediction and distribution-free inference](https://www.youtube.com/watch?v=s7NPuCgQtfs) | Rina Foygel Barber, CIRM | 56m 45s | Full video; focus on the second half for online conformal prediction | A research-level treatment of holdout conformal, calibration, weighted/local methods and online prediction | Core |
| 2 | [Conformal Prediction: uncertainty quantification to humanise models](https://www.youtube.com/watch?v=EJVD-jU1A44) | Vincenzo Ventriglia, PyCon DE & PyData 2025 | 30m | 3:48–6:17; 14:34–23:15 | Includes conformal calibration, a time-series application and a discussion of guarantees | Core |
| 3 | [Uncertainty quantification: How much can you trust your machine learning model?](https://www.youtube.com/watch?v=sKGtZyVyMM0) | Mojtaba Farmanbar, PyData Amsterdam 2024 | 31m | 10:16–24:06 | A practical split-conformal explanation and implementation example | Supplementary |
| 4 | [Adaptive Prediction Intervals](https://www.youtube.com/watch?v=t56zcfj51aU) | Andro Sabashvili, PyData Paris 2024 | 33m | 1:50–7:15; 18:20–27:24 | Compares adaptive/local interval approaches; useful related work, but these alternatives are not implemented in ConformalTS | Supplementary |

### Papers

| Paper | Authors / publication | Direct paper PDF | Read | Why it matters | Priority |
|---|---|---|---|---|---|
| Adaptive Conformal Inference Under Distribution Shift | Isaac Gibbs and Emmanuel Candès, NeurIPS 2021 | [Direct PDF](https://arxiv.org/pdf/2106.00170) | Sections 1–3; work through the update equation and long-run coverage discussion | Primary reference for the ACI method implemented in this project | Core |
| Conformal Inference for Online Prediction with Arbitrary Distribution Shifts | Isaac Gibbs and Emmanuel Candès, *Journal of Machine Learning Research*, 25(162), 2024 | [Direct PDF](https://jmlr.org/papers/volume25/22-1218/22-1218.pdf) | Sections 1–3 | More general online conformal inference; related work, not the project's exact implementation | Supplementary |
| Adaptive Conformal Predictions for Time Series | Maxime Zaffran, Olivier Feron, Yannig Goude, Julie Josse and Aymeric Dieuleveut, ICML 2022 (PMLR 162) | [Direct PDF](https://proceedings.mlr.press/v162/zaffran22a/zaffran22a.pdf) | Introduction and method overview; inspect the experiments on electricity series | Time-series-specific adaptive conformal research; AgACI is not implemented in this project | Core |
| Conformal Prediction Beyond Exchangeability | Rina Foygel Barber, Emmanuel J. Candès, Aaditya Ramdas and Ryan J. Tibshirani, *Annals of Statistics*, 51(2), 2023 | [Direct PDF](https://arxiv.org/pdf/2202.13415) | Introduction and the sections on validity under distribution shift | Helps frame what can and cannot be claimed when observations are dependent or shifted | Supplementary |

## Week 4: Evaluation and research interpretation

Cross-dataset evaluation on the Appliances dataset, robustness interpretation, validation/testing, reproducibility and the final report. Plan: [week4/README.md](week4/README.md).

### Videos

| # | Video (direct link) | Speaker / channel | Full runtime | Watch | Why it is included | Priority |
|---|---|---|---:|---|---|---|
| 1 | [How to Write a Great Research Paper](https://www.youtube.com/watch?v=MXIXkVMbUuA) | Simon Peyton Jones, PLMW @ ICFP 2023 | 1h 11m | 8:01–38:24; 46:51–1:00:30 | How to state a research contribution, structure a paper and make examples readable | Core |
| 2 | [How To Write Papers So People Can Read Them](https://www.youtube.com/watch?v=XpgJ31GKPWI) | Derek Dreyer, PLMW @ ICFP 2020 | 48m | Full video | Concrete principles for clear technical writing and coherent paragraphs | Core |
| 3 | [Testing with Pytest for Data Science](https://www.youtube.com/watch?v=dY1nNtDTruE) | Ravin Kumar, PyData LA 2018 | 1h 28m | 34:57–1:12:38 | Practical tests, fixtures and mocking for data-science code | Core |
| 4 | [Data Validation for Data Science](https://www.youtube.com/watch?v=FuUE6an5bXI) | Natan Mish, PyData London 2022 | 1h 24m | 7:23–16:00; 47:05–1:00:00 | Data quality, schema validation and detecting malformed input; relevant to CSV mode | Supplementary |
| 5 | [Transforming a Jupyter Notebook into a Reproducible Pipeline for ML Experiments](https://www.youtube.com/watch?v=2JRc7ZUGz2s) | Rob de Wit, PyCon US 2023 | 26m | Full video | Reproducible experiment structure and tracking notebook-to-code changes | Supplementary |

### Papers

| Paper | Authors / publication | Direct paper PDF | Read | Why it matters | Priority |
|---|---|---|---|---|---|
| Improving Reproducibility in Machine Learning Research | Joelle Pineau et al., *Journal of Machine Learning Research*, 22, 2021 | [Direct PDF](https://www.jmlr.org/papers/volume22/20-303/20-303.pdf) | Introduction and reproducibility checklist | A practical reference for recording configurations, datasets, evaluation and limitations | Core |
| Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting | Haoyi Zhou et al., AAAI 2021 | [Direct PDF](https://arxiv.org/pdf/2012.07436) | Dataset section describing the ETT benchmark; do not study the Transformer architecture for this project | Provides context for the ETTh1 benchmark used in our experiments | Supplementary |
| Data Driven Prediction Models of Energy Use of Appliances in a Low-Energy House | Luis M. Candanedo, Véronique Feldheim and Dominique Deramaix, *Energy and Buildings*, 140, 2017 | [Direct PDF](https://docnum.umons.ac.be/Access/WebOpenAccess/GetDocument.aspx?Filename=1-s2.0-S0378778816308970-main.pdf&GuidTicket=de06e4fe-1fe3-4ad8-9002-bb16a8a122e2) | Dataset, methods and data description | Primary source for the Appliances energy dataset used as the second domain | Core |

---

**Reading expectation:** For each paper, write a short note with (1) the problem, (2) the method or assumption, (3) the evidence, and (4) one limitation relevant to ConformalTS. Do not claim that an external paper's guarantee automatically applies to this project's dependent time series.
