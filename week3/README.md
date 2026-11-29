# Week 3: ACI and distribution shifts

[Previous: Week 2](../week2/README.md) | [Project home](../README.md) | [Next: Week 4](../week4/README.md)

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
- [ ] Discuss failures and trade-offs: does ACI buy coverage with width, and when does it not help?

**Done when:** the full ETTh1 shift grid runs reproducibly, per-origin and aggregate tables are saved, and the team can
explain each result without assuming ACI always wins.

**Papers**
1. Gibbs and Candes, *Adaptive Conformal Inference Under Distribution Shift*
   ([arXiv 2106.00170](https://arxiv.org/abs/2106.00170), NeurIPS 2021). Focus on the online update and the long-run
   coverage statement.
2. Skim, as related work only: Gibbs and Candes, *Conformal Inference for Online Prediction with Arbitrary Distribution
   Shifts* ([JMLR 25(162), 2024](https://jmlr.org/papers/v25/22-1218.html)), which adapts the step size. Not implemented.

**Videos (search links; pick the best match)**
1. [Adaptive conformal inference under distribution shift](https://www.youtube.com/results?search_query=adaptive+conformal+inference+distribution+shift+Gibbs+Candes+talk)
2. [Distribution shift and concept drift](https://www.youtube.com/results?search_query=distribution+shift+concept+drift+machine+learning+lecture)
3. [Online learning and regret, introduction](https://www.youtube.com/results?search_query=online+learning+regret+introduction+lecture)

**Checkpoint:** changing a future target changes no earlier forecast or interval.
