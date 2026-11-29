# Risks and fallbacks

| Risk | Fallback |
|---|---|
| A dataset download fails in Colab | Upload the CSV when the notebook prompts; the loader keeps only the timestamp and target |
| Three origins are too slow | Use two origins, and state the limitation in the report instead of silently reducing the protocol |
| ACI barely differs from split conformal | Report it, examine gamma sensitivity and the boundary-hit rate; do not change the conclusion to fit expectations |
| Level shifts barely hurt a lag-1 forecaster | Report that finding; scale shifts and the natural holdout give the contrast |
| Paper mathematics feels heavy | Read the introductions and algorithm boxes first, proofs only if time allows |
| Timestamps are irregular or have gaps | Reject by default; use `missing="ffill"` only as a documented, past-only choice |
| Appliances target is spiky and heavy-tailed | Keep the series as is (no fabricated cleaning); discuss Gaussian-assumption failure using the Q-Q plot |
| Merge conflicts in a shared codebase | Small pull requests, one reviewer each, and a shared `config.py` instead of copied constants |
| Results are weaker than hoped | A carefully reported weak or mixed result is still a valid research outcome |
