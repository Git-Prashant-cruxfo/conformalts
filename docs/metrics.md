# Metrics

| Metric | Meaning | Interpretation |
|---|---|---|
| Empirical coverage | Fraction of evaluated outcomes inside the interval | Compare with stated nominal level; not a per-step guarantee |
| Mean interval width | Average length of the interval | Narrower is preferable at comparable coverage |
| Winkler / interval score | Width plus a penalty when the truth falls outside | Lower is better |
| Rolling coverage | Trailing-window fraction covered | Use to expose temporal changes; warm-up rows are undefined |

Report nominal coverage, calibration size, evaluation size, ACI step size, and score-window length alongside results. Standard split conformal's finite-sample coverage argument requires exchangeability; time-series dependence and distribution shift can break that assumption. ACI targets long-run coverage frequency under its online protocol, not coverage at every individual prediction.
