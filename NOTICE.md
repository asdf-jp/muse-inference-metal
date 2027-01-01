# muse-inference-metal — attribution and changes

Copyright 2026 ASDF Inc.

ASDF Inc.'s original contributions are licensed under the [Apache License, Version 2.0](LICENSE). See the [scope of the license](metal/docs/distribution.md#project-license). This notice is informational and does not modify any license.

This independent derivative of `muse-inference` is not provided, sponsored or endorsed by Meta, Apple, Google or the upstream contributors. Apple, Mac, macOS and Xcode are trademarks of Apple Inc. Product names identify the upstream software and tested hardware.

Keep this file, [the license texts and provenance](metal/notices/inputs/), [the Helion notice](metal/notices/Helion-BSD.txt) and the original file notices together. Paths to the “root” in retained upstream headers refer to the respective upstream project. See the [per-layer map](metal/notices/inputs/file-map.csv) and [distribution guide](metal/docs/distribution.md) for details.

| Material present as a modification, excerpt or adaptation | Upstream attribution and applicable text |
|---|---|
| Direct changes to [the chat adapter](python/src/muse_inference/_glimmer_chat.py) and [request handling](python/src/muse_inference/_m5_requests.py) and adapted comparison launchers `bench/one_capture.py` and `bench/slot_control.py` | Copyright (c) Meta Platforms, Inc. and affiliates. [Muse, pinned source](https://github.com/meta-models/muse-inference/blob/0cad95b10701044ebd21a02d49736fc519d7fbbc/LICENSE) · [Apache License 2.0](metal/notices/inputs/Apache-2.0.txt) |
| ExecuTorch native patch context, scheduler derivatives, registry interfaces and `_vendor` Python patches | Copyright (c) Meta Platforms, Inc. and affiliates and the other copyright holders listed in the [complete BSD notice, conditions and disclaimer](metal/notices/inputs/ExecuTorch-BSD.txt) · [pinned source](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/LICENSE) |
| Changes to MLX's Metal loader and device implementation, embedded MLX Steel attention sources in Exact | Copyright © 2023 Apple Inc. Individual source headers also carry Apple notices dated 2024, 2025 and 2024–26. [MIT notice](metal/notices/inputs/MLX-MIT.txt) · [pinned source](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/LICENSE) |
| Upstream kernel capture provenance | Copyright (c) Meta Platforms, Inc. and affiliates. [Helion BSD notice](metal/notices/Helion-BSD.txt). The pinned ExecuTorch tree supplies generated registries. No Helion installation is shipped. |

## Changes

- The fork adds a separate [Gemma 4 text runtime](metal/docs/gemma4-runtime.md), Metal kernels, Assistant conversion and calibration, and an adapter for the unmodified muse-inference rc7 server. [Gemma inputs and tooling](metal/docs/distribution.md#gemma-models-and-tools) have their own inventory. Google and MLX Community checkpoints, templates and adapted draft weights are obtained or produced separately.

- The Glimmer Exact layer changes frontend counting, batching, scheduling, cache handling, small matrix paths, attention and speculative verification to reproduce the single-slot reference.
- The Glimmer Turbo layer changes input reuse, scheduling, KV storage, kernel dispatch, numerical paths and speculative decoding. The benchmark launcher adapts the Muse server to configure temporary cache slots.
- Both Glimmer builds load their own Metal library. The validation layers add tracing and fixed-history replay to separate test builds.
- This repository also contains build, verification and benchmarking tools, synthetic workloads and measurement summaries. Additional notices for the external source inputs are collected in [native-inputs.txt](metal/notices/inputs/native-inputs.txt). Their inclusion does not mean the corresponding libraries are distributed.

The Metal source archive excludes model files, tokenizer assets, wheels, SDKs, prebuilt workers and private logs. The inherited Git history and complete repository include upstream tokenizer assets and examples. See [what is packaged](metal/docs/distribution.md).
