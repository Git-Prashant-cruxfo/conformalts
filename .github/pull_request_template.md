## What changed and why

Closes #

## Summary & Verification

Fill in all four items (see [docs/pr_explanation_template.md](../docs/pr_explanation_template.md)):

1. **What changed:**
2. **Why the change is required:**
3. **How it was checked:**
4. **Observed result / behaviour:**

## Checks

- [ ] `python -m pytest` passes (mandatory for any code or test change)
- [ ] No future information is used and all interval methods still share the same forecasts, calibration block and test timestamps
- [ ] Individual Week 2 reports and executed notebooks remain outside the public repository; no personal midterm files
  are uploaded to GitHub
- [ ] Collaborative GitHub contributions begin only after the mentor-approved baseline handoff
- [ ] The Week 4 final submission is one team report PDF and one canonical executable notebook
- [ ] Only mentors regenerate the canonical root `ConformalTS_Colab.ipynb` from `src/conformalts/`; Week 4's final
  notebook remains identical to that canonical notebook after final validation
- [ ] Experiment log updated if benchmark results changed
- [ ] Reviewed by a peer, then approved by a mentor
