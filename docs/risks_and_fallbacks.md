# Risks and fallbacks

| Risk | Fallback |
|---|---|
| LSTM is slow on free Colab | Use a small MLP on lag features, or cut to LightGBM and ARIMA only |
| Full grid takes too long | 2 datasets x 2 models x 4 methods is enough |
| ACI result is weaker than the paper | Analyse why (gamma, volatility, data length) |
| Paper maths feels heavy | Read the intro and algorithm boxes first, then the proofs only if time allows |
| Dataset download fails | Switch to another dataset from Section 3 |
