# ConformalTS Collaboration Manual

The project has two phases for two mentors and ten mentees.

## Phase 1: Weeks 1-2, individual work

Every mentee independently:

- studies the research question, videos and papers;
- uses a personal temporary Colab session;
- runs the ETTh1 baseline with `RUN_MODE = "week2_baseline"`;
- understands seasonal-naive, LightGBM, Gaussian and Split Conformal methods;
- verifies all three rolling origins and residual diagnostics; and
- prepares one report PDF and one executed notebook snapshot.

Week 1 has no submission. Week 2 has ten individual submissions, not one team submission. Personal files go through the
official WiDS process or organiser instructions and must not be uploaded as ten copies to the public repository.

WhatsApp is the support channel for doubts. GitHub remains a read-only learning and code-reference repository during
this phase. No Issues, forks, Pull Requests or shared research records are required.

## Handoff after the individual midterm

Mentors:

1. review the individual reports and notebook outputs;
2. verify that results follow the fixed protocol;
3. resolve reproducibility discrepancies;
4. establish one mentor-verified ETTh1 baseline using the canonical pipeline; and
5. preserve the verified baseline and metadata in the shared research records.

Mentors do not average individual results or choose the most favourable result. The collaborative phase begins only
after this handoff.

## Phase 2: Weeks 3-4, collaborative work

The team jointly:

- studies and evaluates ACI;
- runs predeclared ETTh1 level and scale shifts;
- compares results with the verified baseline;
- evaluates gamma sensitivity, rolling coverage, width and recovery behaviour;
- runs the Appliances benchmark and cross-dataset analysis;
- completes the common CSV upload exercise;
- validates reproducibility; and
- prepares, reviews and fact-checks one final report.

GitHub Issues record durable observations and tracked work. Forks and Pull Requests are used for actual code or
documentation changes. One mentee reviews each change before mentor approval.

## Four-week operating plan

| Week | Participation | GitHub activity | Submission |
|---|---|---|---|
| 1 | Individual learning | None required | None |
| 2 | Individual baseline experiments | None required | Ten individual midterm files |
| 3 | Collaborative ACI and shifts | Shared records and tracked work | None |
| 4 | Collaborative cross-dataset analysis and reporting | Shared records and reviewed changes | One team package |

## Platform responsibilities

The project has no scheduled meetings, live lectures, presentations, video calls or attendance requirements.

| Platform | Role |
|---|---|
| WhatsApp | Questions, mentor support, coordination and preliminary discussion |
| GitHub | Public learning materials, canonical code, verified shared records and reviewed changes |
| Google Colab | Individual Week 1-2 execution and shared Phase 2 experiment execution |

Do not publish the private WhatsApp invitation or participant details. Do not add all ten mentees as GitHub
collaborators.

## Final team package

At the end of Week 4, the team submits:

1. one well-researched final report PDF; and
2. one final executable `ConformalTS_Colab.ipynb`.

The official WiDS manager supplies the submission links. GitHub does not replace the official portal.
