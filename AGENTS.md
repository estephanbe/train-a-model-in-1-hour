# AGENTS.md

Rules for any coding agent working in this repository. They apply at all times
and take precedence over any plan or task instruction. If a plan asks for
something these rules forbid, stop and ask Bisharah.

This repo is a small demonstration of training an English-text readability model.
Do not write planning notes or working documents into it unless asked.

## Model and data rules

- Models train and run on our own machines and never call an LLM API.
- `data/val.csv` is the held-out evaluation set. Never use it to train, tune,
  select models or thresholds, or write rules.
- The dataset is not ours to publish. Never commit `data/`, passages from it, or
  lists of its words or rows.

## Honesty

- Every metric, table or claim in the repo must come from an actual run.
  Never invent, estimate or round up a number.
- Report failures, regressions and shortcuts plainly. Do not hide them.
- Do not claim anything was tested or verified unless it was.

## Git

- Keep commits small, with one logical change each.
- Never force-push, and never delete a branch or a tag, without asking.
- Do not change the git remote, the hooks, repo visibility or git config.
- Never commit secrets, tokens, credentials or personal data.
- Never commit large files: model weights, checkpoints, caches, virtualenvs.
  Keep them in gitignored paths (`checkpoints/`, `.venv/`).

## Files and system

- Work only inside this repository. Do not read, write or delete anything outside it.
- Never modify the local dataset (`data/train.csv`, `data/val.csv`).
- No destructive commands: no `rm -rf` outside generated folders, no
  `git clean -fdx`, no `git reset --hard`, no `git checkout -- .` over
  uncommitted work. If something seems to need one, ask first.
- Install dependencies into the project environment only (`uv`, `.venv/`).
  No global installs, no `sudo`, no system configuration changes.
- Network use is limited to installing packages and downloading open model
  weights. Do not upload data or code anywhere.

## Outward actions

- Never send anything on Bisharah's behalf: no emails, messages, GitHub issues,
  PR comments or posts. Pushing to this repo's own remote is the only outward
  action allowed.

## When unsure

Stop and ask. A short question costs less than an action that is hard to undo.
