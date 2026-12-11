# Pull Request Explanation Template

Include this short section in pull requests opened via [the pull request template](../.github/pull_request_template.md).
Deliberate code breaking is **not** required for routine documentation, analysis or validation pull requests; actual code
changes must include passing test results.

```markdown
## Summary & Verification

1. **What changed:**
   <!-- Exact files, documentation sections, results or code fixes updated. -->

2. **Why the change is required:**
   <!-- Methodological, mathematical, documentation or bug-fix reason in your own words. -->

3. **How it was checked:**
   <!-- Commands run (`python -m pytest`, `python tools/build_notebook.py --check`), Colab cells executed or figures checked. -->

4. **Observed result / behaviour:**
   <!-- Actual test output, metric behaviour or verification outcome (and any remaining caveats). -->
```
