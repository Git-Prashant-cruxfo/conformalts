# Learning Resources Index

Each weekly page is **self-contained**: open the guide for the week you are working on to find its full teaching notes,
ordered videos (with verified runtimes and watch timestamps), direct PDF paper links (with assigned sections), practical
activities and completion checklist.

| Week | Topic | Complete self-contained guide & resources |
|---|---|---|
| Week 1 | Foundations of time-series forecasting, conformal prediction, `(n+1)` rank and separate bias block | [Week 1 guide & resources](week1/README.md#week-1-resources-follow-in-order) |
| Week 2 | Seasonal naive, LightGBM lags, Gaussian & Split Conformal intervals, metrics and Q-Q diagnostics | [Week 2 guide & resources](week2/README.md#week-2-resources-follow-in-order) |
| Week 3 | Adaptive Conformal Inference (ACI), causal updates, level/scale shifts and recovery diagnostics | [Week 3 guide & resources](week3/README.md#week-3-resources-follow-in-order) |
| Week 4 | Cross-dataset evaluation (UCI Appliances), robustness, CSV-upload mode and 6-8 page well-researched report | [Week 4 guide & resources](week4/README.md#week-4-resources-follow-in-order) |

**General forecasting textbook (free online):** Rob J. Hyndman and George Athanasopoulos, *Forecasting: Principles and
Practice*, 3rd ed., <https://otexts.com/fpp3/>.

**How to use the readings:**
* Watch **Core** videos and read the assigned **Core** paper sections before optional **Supplementary** items.
* For each paper, write a short note covering (1) the problem, (2) the method or assumption, (3) the evidence, and (4) one
  limitation relevant to ConformalTS. Never claim that a paper's i.i.d. or unclipped guarantee automatically holds on
  dependent or shifted time series.
* Maintainers can re-verify external video titles, runtimes and PDF HTTP responses across the weekly guides with
  `python tools/check_resource_links.py` (requires internet access; automated publisher/TLS checks may need manual browser
  confirmation).
