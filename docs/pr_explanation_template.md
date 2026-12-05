# Pull Request Explanation Template

Every mentee pull request must include this four-part explanation section (copy into the PR description when opening a
PR via [the pull request template](../.github/pull_request_template.md)):

```markdown
## Mentee Explanation

1. **What I changed:**
   <!-- Summarize the exact files and functions/sections you modified or added. -->

2. **Why the formula / step is correct (in my own words):**
   <!-- Explain the mathematical or methodological reason (e.g., leakage boundary, frozen bias block, rank rule, or ACI update order). -->

3. **What I predicted before running it and what actually happened:**
   <!-- State your expectation prior to running tests/notebook cells, then paste the observed outcome or metrics. -->

4. **One thing I tried breaking and which test caught it:**
   <!-- Describe one deliberate local fault you introduced to verify your understanding (reverted before committing) and name the exact pytest test that failed. -->
```
