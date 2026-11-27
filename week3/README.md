# Week 3: Adaptive conformal inference under shift

[Previous: Week 2](../week2/README.md) | [Project home](../README.md) | [Next: Week 4](../week4/README.md)

**Goal:** test whether online adaptation changes long-run coverage and interval width during temporal distribution shift.

**Tasks**
- [ ] Implement ACI's update `alpha_(t+1) = alpha_t + gamma * (alpha - miss_t)` and document the chosen `gamma` and score-window policy.
- [ ] Run Gaussian, split-conformal, and ACI intervals on ETTh1.
- [ ] Inject a controlled level shift into a held-out segment and compare coverage and width before and after the shift.
- [ ] Plot rolling coverage and report the adaptation/width trade-off without claiming that ACI always outperforms fixed conformal.

**Done when:** one chronological experiment shows the measured performance of all three methods on both the original and shifted series.

**Paper**
1. Gibbs and Candes, *Adaptive Conformal Inference Under Distribution Shift* ([arXiv 2106.00170](https://arxiv.org/abs/2106.00170), NeurIPS 2021). Focus on the online update and long-run coverage interpretation.

**Videos**
1. [Adaptive conformal inference under distribution shift](https://www.youtube.com/results?search_query=adaptive+conformal+inference+distribution+shift+Gibbs+Candes+talk)
2. [Distribution shift and concept drift](https://www.youtube.com/results?search_query=distribution+shift+concept+drift+machine+learning+lecture)

**Checkpoint:** ACI intervals update only after each corresponding target value is observed; no future target values are used to form an interval.
