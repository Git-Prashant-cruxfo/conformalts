# Week 1: Probability foundations

[Project home](../README.md) | [Next: Week 2](../week2/README.md)

**Goal:** understand why the coverage guarantee holds, and build the evaluation harness.

**Tasks**
- [ ] Read the papers below.
- [ ] Build the data loader, walk-forward split function and all metrics.
- [ ] Implement **split conformal prediction** from scratch on a simple regression model.
- [ ] Simulate on synthetic i.i.d. data and plot coverage over 1,000 runs. It should sit at or slightly above 90%.

**Done when:** you can explain why the (n+1) appears in the quantile formula.

**Papers (2)**
1. Angelopoulos and Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* ([arXiv 2107.07511](https://arxiv.org/abs/2107.07511)). Read Parts 1 and 2 only, about 20 pages.
2. Shafer and Vovk, *A Tutorial on Conformal Prediction* ([arXiv 0706.3188](https://arxiv.org/abs/0706.3188), JMLR 2008). Read sections 1 and 2, about 12 pages.
- Optional: Lei et al., *Distribution-Free Predictive Inference for Regression* ([arXiv 1604.04173](https://arxiv.org/abs/1604.04173)).

**Videos (6; lengths vary, watch at 1.25x)**
1. [3Blue1Brown: But what is the Central Limit Theorem?](https://www.youtube.com/results?search_query=3Blue1Brown+But+what+is+the+Central+Limit+Theorem)
2. [MIT 6.041 Probability: law of large numbers and inequalities](https://www.youtube.com/results?search_query=MIT+6.041+probability+law+of+large+numbers+lecture)
3. [StatQuest: Quantiles and percentiles](https://www.youtube.com/results?search_query=StatQuest+quantiles+and+percentiles)
4. [StatQuest: Confidence intervals](https://www.youtube.com/results?search_query=StatQuest+confidence+intervals)
5. [Angelopoulos: conformal prediction tutorial talk](https://www.youtube.com/results?search_query=Anastasios+Angelopoulos+conformal+prediction+tutorial)
6. [Candes: conformal inference talk](https://www.youtube.com/results?search_query=Emmanuel+Candes+conformal+inference+talk)

**Checkpoint (day 4):** harness and split conformal run on synthetic data. If not, simplify the setup before Day 5.
