# Resources

The main catalogue of readings and recorded videos, organised by week. The weekly READMEs link here instead of
repeating the lists. Everything is self-paced: **core** items are the essential preparation (roughly 30-40 minutes of
video per week), **supplementary** items are optional. Videos are recordings, not live sessions.

Video links are direct `youtube.com/watch` links. A `?` in the length column means the length has not been
confirmed yet; `python tools/check_resource_links.py` prints each video's current title, channel and length and flags
any link that no longer matches. Open a link once before relying on it, and fix this file by pull request if it has moved.

Textbook for forecasting basics (free online): Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*,
3rd ed., <https://otexts.com/fpp3/>.

## Week 1: Statistical foundations and conformal prediction

Probability, quantiles, residuals, prediction intervals, exchangeability, conformal prediction, and the time-series
basics the project needs (no prior forecasting experience required: read fpp3 Chapter 2 on time-series graphics for
trend, seasonality and autocorrelation). Plan: [week1/README.md](week1/README.md).

**Videos**

| # | Title | Speaker / channel | Length | Why it matters | Type |
|---|---|---|---|---|---|
| 1 | [Quantiles and Percentiles, Clearly Explained!!!](https://www.youtube.com/watch?v=IFKQLDmRK0Y) | Josh Starmer, StatQuest with Josh Starmer | 6:30 | What a quantile is, which every interval radius below relies on | Core |
| 2 | [A Tutorial on Conformal Prediction](https://www.youtube.com/watch?v=nql000Lu_iE) (Part 1 of 3) | Anastasios Angelopoulos and Stephen Bates | ? | The split-conformal recipe and its coverage guarantee, from the authors of the main reading | Core |
| 3 | [Uncertainty Quantification (1): Enter Conformal Predictors](https://www.youtube.com/watch?v=xZbuFKWV5NA) | Mahdi Torabi Rad | ? | Intuition for conformal predictors and exchangeability | Core |
| 4 | [Uncertainty Quantification (3): From Full to Split Conformal Methods](https://www.youtube.com/watch?v=YigGJfsCjDk) | Mahdi Torabi Rad | ? | Why we use the cheap split version of conformal prediction | Core |
| 5 | [Conformal Prediction Tutorial](https://www.youtube.com/watch?v=0MsGri8nmJQ) | Henrik Linusson | ? | A second, independent introduction | Supplementary |

**Papers**

| Paper | Authors | Venue | Link | Read | Why it matters | Type |
|---|---|---|---|---|---|---|
| A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification | Angelopoulos and Bates | Foundations and Trends in Machine Learning 16(4), 2023 | [arXiv 2107.07511](https://arxiv.org/abs/2107.07511) | The first two parts: the split-conformal recipe and its regression examples | The main reading: the `(n+1)` correction and marginal coverage | Core |
| A Tutorial on Conformal Prediction | Shafer and Vovk | Journal of Machine Learning Research 9, 2008 | [JMLR](https://jmlr.org/papers/v9/shafer08a.html), [arXiv 0706.3188](https://arxiv.org/abs/0706.3188) | Sections 1 and 2 | Where exchangeability comes from and why the guarantee holds | Core |
| Distribution-Free Predictive Inference for Regression | Lei, G'Sell, Rinaldo, Tibshirani and Wasserman | Journal of the American Statistical Association 113(523), 2018 | [arXiv 1604.04173](https://arxiv.org/abs/1604.04173) | Sections 1 and 2 (split conformal) | The regression version of split conformal that we implement | Supplementary |

## Week 2: Forecasting and calibration

Seasonal-naive forecasting, LightGBM with past-only lag features, chronological validation, Gaussian and Split
Conformal intervals, and evaluation metrics. Includes the mid-term submission. Plan: [week2/README.md](week2/README.md).
Textbook: fpp3 Sections 5.2 (simple methods, including seasonal naive), 5.5 (prediction intervals) and 5.8-5.9
(evaluating point and interval forecasts).

**Videos**

| # | Title | Speaker / channel | Length | Why it matters | Type |
|---|---|---|---|---|---|
| 1 | [Kishan Manani - Feature Engineering for Time Series Forecasting \| PyData London 2022](https://www.youtube.com/watch?v=9QtL7m3YS9I) | Kishan Manani, PyData | about 45 min (conference slot) | Lag features, leakage and chronological validation for tree models such as LightGBM | Core |
| 2 | [Quantifying Uncertainty in Time Series Forecasting](https://www.youtube.com/watch?v=Bj1U-Rrxk48) | Max Mergenthaler and Fede Garza, Nixtla | ? | Prediction intervals for forecasts, including conformal ones | Core |
| 3 | [Understanding, Generating, and Evaluating Prediction Intervals - posit conf 2024](https://www.youtube.com/watch?v=QT3SsD1kTj8) | Bryan Shalloway, Posit | ? | Coverage versus width, the trade-off our metrics measure | Core |
| 4 | [StatQuest: Quantile-Quantile Plots (QQ plots), Clearly Explained](https://www.youtube.com/watch?v=okjYjClSjOg) | Josh Starmer, StatQuest with Josh Starmer | 6:56 | Reading the Q-Q plot that tests the Gaussian-residual assumption | Core |
| 5 | [Leveraging conformal prediction for calibrated probabilistic time series forecast](https://www.youtube.com/watch?v=--WcrDRtrYk) | Inge van den Ende, Dexter Energy | ? | Conformal intervals on energy forecasts | Supplementary |
| 6 | [An introduction to conformal prediction - PyLadies Amsterdam](https://www.youtube.com/watch?v=QFtdTyIWrz8) | Inge van den Ende | ? | A Python walk-through of split conformal | Supplementary |

**Papers**

| Paper | Authors | Venue | Link | Read | Why it matters | Type |
|---|---|---|---|---|---|---|
| Another look at measures of forecast accuracy | Hyndman and Koehler | International Journal of Forecasting 22(4), 2006 | [doi:10.1016/j.ijforecast.2006.03.001](https://doi.org/10.1016/j.ijforecast.2006.03.001) | Sections 1-3 | MAE, RMSE and why the seasonal-naive forecast is the benchmark | Core |
| LightGBM: A Highly Efficient Gradient Boosting Decision Tree | Ke, Meng, Finley, Wang, Chen, Ma, Ye and Liu | Advances in Neural Information Processing Systems 30, 2017 | [NeurIPS](https://papers.nips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) | Sections 1 and 2; skim 3 and 4 | What the forecaster is and which settings matter | Core |
| Strictly Proper Scoring Rules, Prediction, and Estimation | Gneiting and Raftery | Journal of the American Statistical Association 102(477), 2007 | [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437) | The section on quantile and interval forecasts (interval score) | The Winkler interval score we report | Supplementary |
| Conformal Prediction Under Covariate Shift | Tibshirani, Barber, Candes and Ramdas | Advances in Neural Information Processing Systems 32, 2019 | [arXiv 1904.06019](https://arxiv.org/abs/1904.06019) | Introduction and Section 2 | Why exchangeability fails and what that costs | Supplementary |

## Week 3: Adaptive conformal inference and distribution shift

Online prediction, the ACI update, level and scale shifts, rolling coverage and the interval-width trade-off.
Plan: [week3/README.md](week3/README.md).

**Videos**

| # | Title | Speaker / channel | Length | Why it matters | Type |
|---|---|---|---|---|---|
| 1 | [CLIMB Evergreen talk with Emmanuel Candes: Conformal Inference when Data is not Exchangeable](https://www.youtube.com/watch?v=D60vtpnkhTU) | Emmanuel Candes, CLIMB | ? | Conformal methods for time series and shift, by a co-author of ACI | Core |
| 2 | [Distribution-free Prediction: Exchangeability and Beyond](https://www.youtube.com/watch?v=HVZDLhW8Kxg) | Rina Foygel Barber, University of Chicago | ? | What breaks without exchangeability and how coverage degrades | Core |
| 3 | [Retrain or not retrain: conformal test martingales for change-point detection](https://www.youtube.com/watch?v=4Ra5KnDEfkw) | Vladimir Vovk, Royal Holloway | ? | Detecting that the data distribution has changed | Core |
| 4 | [Introducing Sequential Predictive Conformal Inference (SPCI)](https://www.youtube.com/watch?v=NQHrTMZ2-XA) | Chen Xu | ? | A related time-series method (not implemented here) for the related-work section | Supplementary |
| 5 | [Conformal prediction under feedback covariate shift for biomolecular design](https://www.youtube.com/watch?v=AOyDjBSQjhk) | Clara Wong-Fannjiang | ? | Another view of shift handled by conformal methods | Supplementary |

**Papers**

| Paper | Authors | Venue | Link | Read | Why it matters | Type |
|---|---|---|---|---|---|---|
| Adaptive Conformal Inference Under Distribution Shift | Gibbs and Candes | Advances in Neural Information Processing Systems 34, 2021 | [arXiv 2106.00170](https://arxiv.org/abs/2106.00170) | Sections 1-3: the online update and the long-run coverage statement | The method this week implements | Core |
| Conformal Inference for Online Prediction with Arbitrary Distribution Shifts | Gibbs and Candes | Journal of Machine Learning Research 25(162), 2024 | [JMLR](https://jmlr.org/papers/v25/22-1218.html), [arXiv 2208.08401](https://arxiv.org/abs/2208.08401) | Introduction only | Related work on step-size adaptation; **not** implemented | Supplementary |
| Adaptive Conformal Predictions for Time Series | Zaffran, Feron, Goude, Josse and Dieuleveut | International Conference on Machine Learning (PMLR 162), 2022 | [arXiv 2202.07282](https://arxiv.org/abs/2202.07282) | Introduction and the ACI experiments | ACI studied on real electricity-forecasting data | Supplementary |

## Week 4: Evaluation and research interpretation

Cross-dataset evaluation, robustness analysis, the limits of coverage guarantees, reproducibility and the final report.
Plan: [week4/README.md](week4/README.md).

**Videos**

| # | Title | Speaker / channel | Length | Why it matters | Type |
|---|---|---|---|---|---|
| 1 | [How to Write a Great Research Paper (7 Excellent Tips)](https://www.youtube.com/watch?v=VEXaUHNmpQw) | Simon Peyton Jones (guest lecture, Cambridge Research Skills module) | about 35 min | Structuring the 6-8 page report around one clear idea | Core |
| 2 | [A Tutorial on Conformal Prediction Part 2: Conditional Coverage and Diagnostics](https://www.youtube.com/watch?v=TRx4a2u-j7M) | Anastasios Angelopoulos and Stephen Bates | ? | What marginal coverage does and does not promise | Core |
| 3 | [Purdue Statistics Theme Seminar, Conformal Prediction in 2022](https://www.youtube.com/watch?v=pjhp1moPvO4) | Emmanuel Candes, Stanford | ? | An overview of the field and its open problems, for the limitations section | Core |
| 4 | [Michael I. Jordan on Conformal Prediction](https://www.youtube.com/watch?v=kSGP4F_ZcBY) | Michael I. Jordan, Berkeley | ? | A broader perspective on guarantees | Supplementary |
| 5 | [Interview with Vladimir Vovk on Conformal Inference](https://www.youtube.com/watch?v=J7o2WJX_xQE) | Vladimir Vovk | ? | The history and intent of conformal prediction | Supplementary |

**Papers**

| Paper | Authors | Venue | Link | Read | Why it matters | Type |
|---|---|---|---|---|---|---|
| Conformal Prediction Beyond Exchangeability | Barber, Candes, Ramdas and Tibshirani | Annals of Statistics 51(2), 2023 | [arXiv 2202.13415](https://arxiv.org/abs/2202.13415) | Introduction and the first sections | The limits and cost of non-exchangeability | Core |
| Data driven prediction models of energy use of appliances in a low-energy house | Candanedo, Feldheim and Deramaix | Energy and Buildings 140, 2017, pp. 81-97 | [doi:10.1016/j.enbuild.2017.01.083](https://doi.org/10.1016/j.enbuild.2017.01.083) | Data description sections | The source of the Appliances dataset | Core |
| Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting | Zhou, Zhang, Peng, Zhang, Li, Xiong and Zhang | AAAI 2021 | [arXiv 2012.07436](https://arxiv.org/abs/2012.07436) | The ETT dataset description | Origin of the ETTh1 benchmark data | Supplementary |
| Improving Reproducibility in Machine Learning Research | Pineau, Vincent-Lamarre, Sinha, Lariviere, Beygelzimer, d'Alche-Buc, Fox and Larochelle | Journal of Machine Learning Research 22(164), 2021 | [arXiv 2003.12206](https://arxiv.org/abs/2003.12206) | The reproducibility checklist | A checklist for the final notebook and report | Supplementary |

## Datasets

* ETTh1: <https://github.com/zhouhaoyi/ETDataset> (cite Zhou et al., Informer, AAAI 2021).
* UCI Appliances Energy Prediction: <https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction>
  (Candanedo 2017, [doi:10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G), CC BY 4.0).
