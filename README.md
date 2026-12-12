# ConformalTS: Reliable Time-Series Forecasting under Distribution Shift

ConformalTS is a four-week research project that compares Gaussian residual intervals, Split Conformal Prediction and
Adaptive Conformal Inference (ACI) when time-series data shows temporal dependence or distribution shifts. The project
combines a fixed scientific protocol, tested code and a reproducible Colab notebook so students can learn the methods,
run the experiments and interpret the results carefully.

## Getting started

- [Open the ConformalTS notebook in Colab](https://colab.research.google.com/github/Git-Prashant-cruxfo/conformalts/blob/master/ConformalTS_Colab.ipynb)
- [Start with the Week 1 guide](week1/README.md)

Use WhatsApp for questions and mentor support. Use GitHub to find the canonical code, research records and reviewed
changes. Use Colab to run the experiments in a temporary session.

## Four-week roadmap

| Week | Work | Outcome |
|---|---|---|
| 1 | Learn time-series forecasting and conformal prediction | Preparation; no submission |
| 2 | Independently run the ETTh1 baseline and interpret the results | Individual report PDF and executed notebook through the official WiDS process |
| 3 | Collaboratively study ACI and evaluate distribution shifts | Verified findings for the shared research |
| 4 | Evaluate Appliances, test CSV mode and complete the research | One team report PDF and one final executable notebook |

The final outcome is one final report PDF and one canonical executable notebook.

## Research question

> How do Gaussian residual intervals, Split Conformal Prediction and Adaptive Conformal Inference compare in coverage,
> interval efficiency and adaptation behaviour when time-series data experiences temporal dependence and distribution
> shifts?

The project does not claim a new conformal algorithm. It provides a reproducible comparison of established methods under
a fixed, clearly documented protocol.

## How the project works

Weeks 1-2 are individual. Students learn the methods, run the ETTh1 baseline and submit their own report and notebook
through the official process.

After the midterm, mentors verify the reference baseline. Weeks 3-4 are collaborative: students compare the baseline
with ACI and shift experiments, evaluate the Appliances dataset, validate CSV upload mode and prepare one shared final
report.

## Project resources

- [Week 1 guide](week1/README.md)
- [Week 2 guide](week2/README.md)
- [Week 3 guide](week3/README.md)
- [Week 4 guide](week4/README.md)
- [Learning resources](RESOURCES.md)
- [Research records](docs/team_research_log.md)
- [Experiment log](docs/experiment_log.md)
- [Results](results/README.md)
- [Report templates](reports/README.md)
- [Contribution guide](CONTRIBUTING.md)
- [Collaboration guide](docs/collaboration.md)

The scientific protocol preserves ETTh1 `OT`, Appliances `Appliances`, one-step-ahead forecasting, 90% nominal
coverage, seasonal-naive and LightGBM baselines, Gaussian and Split Conformal intervals, ACI, three chronological
rolling origins and the predeclared shift and gamma settings.
