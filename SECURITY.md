# Security Policy

## Reporting a vulnerability

Please do not report security vulnerabilities through public issues.

Use GitHub's private vulnerability reporting instead: go to the **Security**
tab of this repository and choose **Report a vulnerability**. That opens a
private advisory visible only to the maintainers.

Please include:

- What the issue is and why you believe it is a security problem
- Steps to reproduce, or a proof of concept
- Affected versions or commits, if you know them
- Any suggested mitigation

We will acknowledge your report and keep you informed as we investigate. Please
give us a reasonable opportunity to release a fix before disclosing publicly.

## Scope

This repository is research and inference code for video generation models. The
issues most relevant here are:

- Code execution reachable through configuration or checkpoint loading. Hydra
  configs can instantiate arbitrary targets, and `torch.load` on an untrusted
  checkpoint can execute code. Treat both configs and checkpoints as trusted
  input, and tell us if you find a path where that assumption is violated
  unexpectedly.
- Path traversal or arbitrary writes through user-supplied paths, such as
  output directories, dataset roots, or experiment definitions.
- Credential handling in the experiment runner. It intentionally reads SSH
  connection details from your `~/.ssh/config`, verifies cluster host keys
  against your known_hosts files, and never stores keys or passwords in
  tracked files; report anything that contradicts that.

Out of scope: the content of generated videos, model weight behaviour, and
vulnerabilities in upstream dependencies, which should go to those projects
directly.

## Model weights and datasets

Model weights are downloaded at run time from their upstream sources and are
not distributed with this repository. Their licenses and provenance are the
upstream publishers' responsibility; see [NOTICE](NOTICE).
