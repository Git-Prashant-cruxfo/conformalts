# Starter GitHub Issues

GitHub Issues and Pull Requests are for the collaborative Phase 2 only. Weeks 1-2 require no GitHub activity.

The optional backlog below contains useful shared tasks for Weeks 3-4. It is not mandatory homework and does not create
ten individual assignments.

## Week 3: ACI and distribution shift

| # | Title | Depends on | Done when |
|---:|---|---|---|
| 1 | Verify the mentor-approved ETTh1 reference baseline | none | The reference commit, protocol and discrepancies are documented in the team research log. |
| 2 | Explain ACI causal order and bounded alpha updates | 1 | A reviewed note traces prediction-before-update and the clipping bounds. |
| 3 | Verify synthetic shifts use training-only statistics | 1 | A reviewed check confirms level and scale definitions. |
| 4 | Run the full ETTh1 shift grid | 2, 3 | All origins, scenarios and gamma values are logged and exported. |
| 5 | Interpret gamma sensitivity | 4 | Coverage, width and boundary rate are compared without test-set tuning. |
| 6 | Interpret rolling coverage, width, misses and recovery | 4 | The team documents behaviour and limitations. |

## Week 4: cross-dataset analysis and final package

| # | Title | Depends on | Done when |
|---:|---|---|---|
| 7 | Run the Appliances benchmark | 4 | The fixed protocol is executed for three origins and all scenarios. |
| 8 | Compare ETTh1 and Appliances | 7 | A reviewed analysis identifies similarities, differences and limitations. |
| 9 | Validate the common CSV upload test | 7 | The UCI file, invalid 150-row copy and exports are verified. |
| 10 | Run final reproducibility QA | 7, 9 | The notebook, tests and builder check pass. |
| 11 | Draft the final report's methods and data sections | 1 | The sections match the canonical protocol and citations. |
| 12 | Draft final results and cross-dataset analysis | 8 | Every table and figure matches the shared result files. |
| 13 | Complete the final report audit | 10, 11, 12 | Claims, equations, figures, citations and limitations are reviewed by the team. |
