# Risks and fallbacks

| Risk | Fallback |
|---|---|
| ETTh1 download is unavailable | Use a compatible user-provided benchmark CSV and record its source |
| Benchmark runtime is too long | Reduce the number of walk-forward windows; keep the same three methods and report the change |
| ACI result is weaker than expected | Analyse the observed behavior (gamma, score window, volatility, data length); do not change the conclusion to fit expectations |
| Paper mathematics feels heavy | Read the introduction and algorithm boxes first, then the proofs only if time allows |
| Sampling cadence cannot be inferred | Ask for the frequency explicitly and validate the timestamp grid |
