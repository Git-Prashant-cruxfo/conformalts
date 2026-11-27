# Week 4: Analysis and delivery

[Previous: Week 3](../week3/README.md) | [Project home](../README.md)

**Goal:** turn results into a defensible research artifact.

**Tasks**
- [ ] **Sanity check:** compare your from-scratch split conformal and CQR against MAPIE (or another library) on one dataset. The numbers should match closely. If not, find the bug.
- [ ] Statistical rigour: report mean and standard deviation over at least 5 seeds or rolling windows.
- [ ] **Failure analysis:** where does each method fail, and why? (Volatility clusters, level shifts, seasonality changes.)
- [ ] Reproduce **one figure** of your choice from the ACI paper on your own data.
- [ ] Build a **Streamlit dashboard** (free on Streamlit Community Cloud or run locally): pick a dataset, model and method, and see forecast, interval and rolling coverage.
- [ ] Write the **end-term report** (6 to 8 pages): question, methods, results, limits.
- [ ] Clean GitHub repo: README, requirements.txt, one command to reproduce the main table.
- [ ] Optional stretch: a small LLM-based assistant that reads your results table and answers questions with numbers taken only from the table.

**Done when:** a stranger can clone the repo, run one script, and reproduce your headline table.

**Papers (2)**
1. Barber, Candes, Ramdas and Tibshirani, *Conformal Prediction Beyond Exchangeability* ([arXiv 2202.13415](https://arxiv.org/abs/2202.13415)). Read the introduction and Sections 1 to 3 only, as the theory behind why this all works.
2. Re-read your most important paper from Weeks 2 and 3 with your final results in hand, and write a half-page on what your experiments confirmed or contradicted.

**Videos (5)**
1. [Walk-forward validation for time series](https://www.youtube.com/results?search_query=walk+forward+validation+time+series+cross+validation)
2. [Streamlit full tutorial for data apps](https://www.youtube.com/results?search_query=Streamlit+full+tutorial+data+app+python)
3. [How to write a machine learning research paper](https://www.youtube.com/results?search_query=how+to+write+a+machine+learning+research+paper+structure)
4. [Reproducible research and GitHub README best practices](https://www.youtube.com/results?search_query=reproducible+data+science+project+github+readme)
5. [Presenting technical results clearly](https://www.youtube.com/results?search_query=how+to+present+data+science+project+results)

**End-term report and project (end of Week 4):** submit the final report and the complete project together.
