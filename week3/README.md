# Week 3: Adaptive conformal inference and distribution shift

[Previous: Week 2](../week2/README.md) | [Project home](../README.md) | [Next: Week 4](../week4/README.md) | [Week 3 papers and videos](../RESOURCES.md#week-3-adaptive-conformal-inference-and-distribution-shift)

**Goal:** implement sequential ACI and measure how all three methods respond to abrupt level and scale shifts.

**Tasks (shared; owners rotate)**
- [ ] Study the ACI update `alpha_(t+1) = alpha_t + gamma (alpha_target - miss_t)` and the projection onto
  `[1/(n+1), n/(n+1)]`; explain why the calibration scores are kept fixed in the primary comparison.
- [ ] Review the sequential ACI code: the interval for time t is built before `y_t` is observed, and the state is
  updated only afterwards. Confirm the leakage tests cover this.
- [ ] Apply controlled shifts to the test stream only, from the predeclared change point, with training-only statistics:
  level +0.5 and +1.0 training SD; scale x1.5 and x2.0.
- [ ] Run all scenarios on all rolling origins for ETTh1 with gamma 0.01, then the 0.005 and 0.02 sensitivity runs.
  Do not pick gamma by test performance.
- [ ] Compare pre- and post-shift coverage and width, rolling coverage, width-inflation ratio, cumulative excess misses,
  recovery time and the boundary-hit rate.
- [ ] Discuss failures and trade-offs in the chat: does ACI buy coverage with width, and when does it not help?

**Done when:** the full ETTh1 shift grid runs reproducibly, per-origin and aggregate tables are saved, and the group can
explain each result without assuming ACI always wins.

**Checkpoint:** changing a future target changes no earlier forecast or interval.
