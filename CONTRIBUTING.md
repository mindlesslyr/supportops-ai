# Contributing to SupportOps AI

hey, thanks for checking this out :)) SupportOps AI is still an MVP. if you tried it and hit a confusing setup step or got a weird answer, that’s already something useful to share. you don’t need a big PR to help.

## Picking something to work on

Take a look at the [open issues](https://github.com/mindlesslyr/supportops-ai/issues). If one sounds fun, leave a quick comment so nobody does the same work twice. Small fixes to docs, tests, or synthetic eval cases can go straight to a PR. For a bigger change, open an issue first so we can agree on what it should do before you spend a weekend on it.

## Running it locally

Use Python 3.12 or newer. From the repo root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The regular tests don’t need Docker or a paid API key. If you want to run the app or work on the n8n workflow, the [README](README.md) has the setup steps and the separate webhook contract test.

## Opening a PR

Fork the repo and branch off `main`. Keep the PR focused, and tell us what changed and how you checked it. If you're fixing an issue, link it. For an eval change, a synthetic ticket, the expected outcome, and what the app actually did are more useful than a score on its own.

Please keep real customer tickets, credentials, and `.env` files out of issues and PRs. If you find a security problem, use the [security reporting instructions](SECURITY.md) instead of opening a public issue.
