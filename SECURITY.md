# Security Policy

This repository holds the Hiwonder NexArm plugins, research policies, tools and docs on top of [LeRobot](https://github.com/huggingface/lerobot). It is a research project with no releases: only the current `main` branch is supported, so reproduce an issue there before reporting it.

## Reporting a vulnerability

Report privately: **do not open a public issue or pull request for a suspected vulnerability.** Use GitHub's ["Report a vulnerability"](https://github.com/khanhthanhdev/lerobot-nexarm/security/advisories/new) form on this repository's Security tab. It reaches the maintainers and keeps the report private until a fix is ready. Please give us a reasonable window to fix it before any public disclosure.

Include:

- the commit SHA you reproduced on;
- the affected file, command or API (for example `lerobot-nexarm-service` or `NexArmFollower`);
- a minimal proof of concept that runs on a clean checkout, with the expected and the actual behaviour;
- the impact: what an attacker gains and what they must control for it to work.

## Where to report what

- **This repository:** the NexArm plugins in `packages/` (including the desktop engine `nexarm_service`, an HTTP server on `127.0.0.1` by default that needs a token when bound to another address), the policy plugins in `policies/`, the scripts and tools, and the CI workflows in `.github/`.
- **LeRobot itself:** bugs in the installed `lerobot` package (its CLIs, dataset and policy loading, Hub access) go upstream, following [LeRobot's security policy](https://github.com/huggingface/lerobot/security/policy).
- **Other dependencies** (TurboVLA, MuJoCo, PyTorch, ...): report to their projects.

## Loading models and datasets from the Hub

Policies and datasets downloaded from the Hugging Face Hub are code and data written by their uploaders. Prefer `safetensors` weights, which cannot execute code on load, over pickle-based formats; read the code before you pass `trust_remote_code=True`; and pin a `revision` (commit hash) for anything you did not upload yourself. A policy also moves a physical arm: run an unknown checkpoint in simulation first. Code execution from loading an untrusted artifact you chose to load is a documented risk, not a vulnerability in this repository.
