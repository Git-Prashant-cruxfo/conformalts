# Metrics

| Metric | Meaning | Target |
|---|---|---|
| Empirical coverage | Fraction of true values inside the interval | Close to 90% |
| Mean interval width | Average length of the interval (narrower is better at equal coverage) | As small as possible |
| Winkler / interval score | Width plus a penalty when the truth falls outside | Lower is better |
| Pinball loss | Quantile forecast accuracy | Lower is better |
| Rolling coverage | Coverage over a sliding window of 200 steps, to expose drift | Stays near 90% |
| MAE / RMSE | Point forecast error | Lower is better |
