# Contributing to ConformalTS

ConformalTS has two phases. The first is individual; the second is collaborative.

## Phase 1: Weeks 1-2, individual work

Mentees do not need Git, a fork, a local setup, a GitHub Issue or a Pull Request.

1. Read the [Week 1](week1/README.md) and [Week 2](week2/README.md) guides.
2. Use a personal temporary Colab session.
3. Run the Week 2 baseline-only experiment with `RUN_MODE = "week2_baseline"`.
4. Understand the methods and independently interpret the results.
5. Prepare one report PDF and one executed notebook snapshot.
6. Submit both files through the official WiDS process or organiser instructions.

Use WhatsApp for questions and mentor support. Do not upload ten personal reports or notebooks to the public repository.
Do not create GitHub Issues or Pull Requests merely for ordinary Week 1-2 participation.

## Phase 2: Weeks 3-4, collaborative work

Collaboration begins only after mentors verify one reference ETTh1 baseline against the canonical pipeline.

1. Discuss findings and proposed work in WhatsApp.
2. Use GitHub Issues for durable observations and tracked work.
3. Use a fork or separate branch for actual code or documentation changes.
4. Explain the evidence and reasoning in a focused Pull Request.
5. Request one mentee review followed by mentor approval.
6. Contribute to one shared final report and one canonical final notebook.

The repository remains public and mentor-controlled. Do not add all ten mentees as repository collaborators.

## Software contribution rules

- Discuss meaningful changes with a mentor first.
- Modify canonical source modules in `src/conformalts/` and add tests.
- Never patch the large embedded notebook library cell.
- Never push directly to `master` or force-push.
- Preserve the fixed scientific protocol unless a mentor-approved issue documents a change.
- Run:

  ```bash
  pip install -r requirements.txt
  python -m pytest
  python tools/build_notebook.py --check
  ```

- Only mentors regenerate the canonical notebook from `src/conformalts/`.
- Never commit raw datasets, credentials, tokens or personal notebook copies.
- Report per-origin results with mean and standard deviation; do not claim significance from three origins.

## Research integrity

AI tools may explain code or polish writing, but they must not invent results, citations or metadata. Every contribution
must be understandable and evidence-based. No student is required to submit a Pull Request every week.
