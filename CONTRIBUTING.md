# Contributing to `muse-inference-metal`

ASDF Inc. added this section for the Metal fork. Start with the [Metal build](README.md), [source layout](metal/docs/source-map.md) and [regression checks](metal/docs/recheck.md). Keep shared changes and model-specific optimizations separate. Include the target hardware, recipe and test results when describing a change.

The following instructions and contribution terms apply to submissions to Meta's upstream project.

## Upstream `muse-inference`

## Develop and test

The Python client, CLI and serving code live in `python/src/muse_inference/`. Wheel build and validation tools live in `packaging/`. Follow **Install from source** in the [upstream README](README.upstream.md) for platform prerequisites and setup of the [ExecuTorch submodule](third-party/executorch).

From the repository root, in an active virtual environment:

```sh
uv pip install -e '.[dev]'
python -m pytest tests
```

To run just the CLI tests, use `python -m pytest tests/test_cli.py`.

## Issues and pull requests

For bugs, include your OS, GPU, `muse-inference` version, the command you ran, and what you expected. Report security issues through [Meta's bug bounty program](https://bugbounty.meta.com/), not a public issue.

Start your branch from `main`. Keep the change focused, add a regression test for a bug fix, and update the relevant guide when user-facing behavior changes. In your pull request, state how you tested the change, including which platforms you exercised. Before your first contribution, complete the [Meta Contributor License Agreement](https://code.facebook.com/cla).

By contributing, you agree that your contributions will be licensed under this repository's [Apache 2.0 license](LICENSE). All participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
