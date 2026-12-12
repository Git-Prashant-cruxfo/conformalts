# Contributing to ConformalTS

ConformalTS has two phases of participation.

## Weeks 1-2: individual learning

Follow the weekly guides, use a temporary Colab session and complete the ETTh1 baseline independently. You do not need
GitHub contribution workflows during this phase.

Submit your report and executed notebook through the official WiDS process or the organiser's instructions. Keep
personal submission files outside the public repository.

## Weeks 3-4: shared research

After the mentor-verified baseline handoff, the team works together on ACI, distribution shifts, the Appliances
benchmark and the final report.

To contribute:

1. Discuss the proposed change in WhatsApp.
2. Use a GitHub Issue when a tracked task or research observation needs a durable record.
3. Work from a fork or separate branch.
4. Make a focused change and explain its evidence and reasoning.
5. Add tests for code changes.
6. Request peer review and mentor approval.

## Engineering expectations

- Do not push directly to `master` or force-push.
- Modify canonical source modules in `src/conformalts/`; do not edit embedded notebook internals directly.
- Preserve the fixed scientific protocol unless an approved issue documents a change.
- Run `pip install -r requirements.txt`, `python -m pytest` and
  `python tools/build_notebook.py --check` for relevant changes.
- Only regenerate the canonical notebook through `python tools/build_notebook.py`.
- Never commit raw datasets, credentials, tokens or personal notebook submissions.

AI tools may help explain code or improve writing, but they must not invent results, citations or metadata.
