## What and why

<!-- What changes, and what problem it solves. Link any related issue. -->

## How it was verified

<!--
Tick what you ran. It is fine to leave boxes unticked: say so rather than
guessing. Most contributors have no GPU or checkpoints, and that is expected.
-->

- [ ] `pytest tests/ kenobi/tests/ hyperdrive/tests/ -m "not integration"`
- [ ] Added or updated tests covering the change
- [ ] Ran a generation smoke test (needs checkpoints and a GPU)
- [ ] Ran a regression gate on a cluster

Not verified locally, and why:

## Checklist

- [ ] No environment-specific data: absolute paths, hostnames, cluster or
      partition names, usernames, IP addresses, or credentials — including in
      comments, docstrings, and test fixtures
- [ ] No test downloads model weights; anything needing a checkpoint skips
      without one
- [ ] New files carry an SPDX header; anything derived from an upstream project
      names it and is recorded in `NOTICE`
- [ ] Documentation updated alongside the code

## Notes for reviewers

<!-- Anything you are unsure about, or that deserves a closer look. -->
