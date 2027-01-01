# How Gemma runs beside Glimmer

[Setup](gemma4.md) · [API](gemma4-api.md) · [Verification](gemma4-checks.md) · [Glimmer source map](source-map.md)

## Shared HTTP application

Both paths end at `muse_inference._vendor.llm_server.server.build_app` from the [pinned rc7 wheel](https://pypi.org/project/muse-inference/0.1.0rc7/).

```text
glimmer.py → scripts/runtime.py → muse_inference serve
           → muse_inference.runtime.serve → glimmer.build_app
           → _vendor.glimmer.serve_batching ────────────────┐
                                                         ├→ _vendor.llm_server.server.build_app
gemma4.py serve → optimizations/gemma4/serving.py ─────────┘
                 serving_factory → Serving → Inference.reply
gemma4.py chat ────────────────────────────→ Inference.reply
```

| Boundary | Responsibility |
|---|---|
| rc7 | Socket binding, HTTP routing, health and model list, typed chat requests, session header resolution and session routes, disconnect monitoring, event streaming, error and usage types, timing headers and client. |
| [Gemma admission](../optimizations/gemma4/admission.py) | Bound raw requests, reject unsupported keys before coercion, check model identity, message order, completion limits and sampling. |
| [Gemma serving](../optimizations/gemma4/serving.py) | Supply the lifespan factory and the adapter methods, serialize GPU work, bound pending jobs, signal cancellation and format chat completions and SSE with the common wire types. Add a path-free settings route. |
| [Gemma chat](../optimizations/gemma4/chat.py) | Use the same local runtime for both front ends. Handle the full text template, byte fallback during incremental decoding, client-visible text, session retention and usage. |

The top-level rc7 model discovery and Glimmer worker implement ExecuTorch artifact and tokenizer contracts. A Gemma MLX safetensors directory has neither the required `.pte`/`.ptn` pair nor a compatible native worker. The serving factory is the common boundary that accepts another engine. No separate server process or RPC protocol is required inside a model instance. The two launchers use distinct, pinned virtual environments and existing rc7 entry points. Glimmer's checkout hashes, recipes, patches and overlay stay intact. The vendor modules are version-specific. Run both sets of tests before changing the rc7 pin.

The pinned `_vendor/llm_server/server.py` in Gemma and the two Glimmer overlays has SHA-256 `753fa077dc1462df5f3e2236e58f1d9144ae8b6d65f75611aee9b929475609a6`. Glimmer Turbo adds an optional `m5_policy` field to its own usage schema. Gemma reports its profile through `/v1/gemma/settings`. The two models use different templates and have different capabilities and admission limits.

One executor thread constructs, operates and releases the MLX runtime. The event loop accepts concurrent clients and runs one job at a time in admission order. It rejects concurrent use of the same named session. A bounded producer buffer limits queued text for a slow SSE consumer. A disconnect can remove a waiting job or signal a running job at a safe point. The worker checks the reserved context before opening a stream. See [limits](gemma4-api.md#responses-retries-and-limits).

## Target and generation

The input lock and [geometry checks](../optimizations/gemma4/weights.py) admit two text exports of the dense 60-layer model. Each group of six layers uses five 1,024-position sliding windows with 256-dimensional heads, then full attention with 512-dimensional heads. Full attention uses Gemma's proportional rotate-half geometry. Each query sees the permitted history and only its ancestors and itself in the current verification tree. No global context sampling, summarization or history trimming is performed.

[Build](../optimizations/gemma4/build.py) compiles [model.cpp](../optimizations/gemma4/model.cpp) with nanobind and MLX. It records source and tool identities and publishes the native generation through a local pointer. The device checks reuse Glimmer's `hardware.inc` and `qualify.inc`. Both public profiles load the same module and Metal library. The C++ policy selects the implementation, including the appropriate packing for mixed and uniform matrices. Target weight codes, scales and biases retain the precision of the export. Extra layouts can consume memory at initialization.

| Module | Start here |
|---|---|
| Prefill and projections | [dispatch.h](../optimizations/gemma4/dispatch.h), [fusion.metal](../optimizations/gemma4/fusion.metal) and their included Metal sources. Maximum chunk 2,560. Short appends have different activation and submission policies. |
| Attention | [attention.metal](../optimizations/gemma4/attention.metal), [cache.h](../optimizations/gemma4/cache.h). Shared immutable INT8 global history. When first sealing, round the prefix down to a multiple of 512 and keep at least 512 recent committed positions in BF16 where available. Further live appends and the local window stay BF16. |
| Proposal | [assistant.py](../optimizations/gemma4/assistant.py) reads target KV and verified hidden states. [lean_tree.h](../optimizations/gemma4/lean_tree.h) and [path_budget.h](../optimizations/gemma4/path_budget.h) implement the planners. [tree.py](../optimizations/gemma4/tree.py) contains rounded rank statistics from synthetic dialogues and measured row costs for scheduling. |
| Selection | [runtime.py](../optimizations/gemma4/runtime.py) and [sample.h](../optimizations/gemma4/sample.h). Position-indexed random draws use the target's full 262,144 logits and requested filters. Follow verified edges while the drawn ID matches. Commit the selected path and discard siblings. No future draw is available to the planner. |

The `tree` field in `check` and `/v1/gemma/settings` names the planner for longer prompts. Standard uses `frontier_lean`. Turbo uses `reach_budget` once the cache contains an INT8 history prefix. With only BF16 history both profiles use `frontier_lean`, retaining their own draft and projection settings. With fewer than eight output slots left, the planner has room only for a short chain and sibling leaves or a single target row. These decisions do not discard any prompt IDs.

Turbo also changes command submission, attention and target-specific projection layouts. The proposal distribution can change the amount and shape of verification work. Even with regular target sampling, changes in floating-point arithmetic, activation precision and tree shape can change the logits and the sampled path. See [measured differences](gemma4-results.md).

## Assistant preparation

[The converter](../optimizations/gemma4/assistant_affine.py) reads a pinned BF16 Assistant. The full draft uses affine 4-bit weights in groups of 64. The Japanese draft keeps a 4-bit body and an 8-bit output matrix for 32,768 IDs. It ranks the pinned tokenizer's strings by script and ID, then stores the selected IDs in index order. A dropped candidate only removes a speculation opportunity. Full W4 is supported on Standard. Turbo requires the calibrated Japanese draft for its planner.

[Calibration](../optimizations/gemma4/calibration/__init__.py) is an offline command using only the locked target, the original Japanese draft and [fictional prompts](../optimizations/gemma4/calibration/scenes.py). It regenerates nine dialogues with two seeds each, checking the input IDs as it replays them. Four turns per conversation yield 72 training sequences. A deterministic rank loss fits 124,160 channel values for four epochs. The [exporter](../optimizations/gemma4/calibration/export.py) folds them into 44 draft normalization and projection scale/bias tensors. Quantized codes and the shortlist remain fixed. User requests never enter calibration.

| Draft directory | Teacher | Allowed target | SHA-256 of local `model.safetensors` |
|---|---|---|---|
| `japanese` | None | Both | `907ae088895a1edc2d276aa70b5d50a7ef02c952d131b724031bf32495fc084b` |
| `full` | None | Both | `dea0e0436ff1a6cddf9a9ab3f19f55ebb5367a467bc5cecf3f205f73f25a6a9f` |
| `turbo` | Mixed oQ4e | Both | `eb1b06f5f286eba06228d7dde9f2acf0675481370f809f0a89ea6fa65569018a` |
| `turbo` | Standard IT | Standard IT | `8d32b896ab45f6b28c5616ddea80c28304bc02a9b1f6afbfe3d3dda58e752881` |

The two calibrated outputs require separate draft roots. Each export binds source, recipe and output hashes. An unrecognized result fails closed. Changing the device, MLX build or teacher can alter generated supervision. If preparation fails, keep the error and environment details and use Standard until the difference can be explained. Do not edit the expected digest to force a match.

## Sessions and branch safety

[Dialogue preparation](../optimizations/gemma4/dialogue.py) renders both the open generation prompt and a historical assistant turn. The open marker can differ from the historical one. The stable checkpoint ends at their exact common ID prefix. A separate open snapshot preserves the original final-row shape for an identical replay. A new request searches only that session's stable ancestors and verifies token equality, cache position and runtime ownership. Generated KV never substitutes for a differently rendered prior answer.

[Encoding reuse](../optimizations/gemma4/encoding.py) checks the complete rendered strings, tokenizer settings and the atomic end marker. Unknown tokenizer contracts fall back to full rendering. The request gets its own cache fork. The target, last verified hidden state and Assistant offset must agree before publishing the snapshot. Cancelled work is discarded. Retention charges unique target KV backing buffers and evicts older snapshots under pressure. No session is serialized to disk.

## Development modes

`build --verification` adds a baseline module. The ordinary module also has a same-shape comparison path. These modes, the teacher replay path and numerical instrumentation are separate from the public profiles. [Run the checks](gemma4-checks.md) to distinguish numerical conformance, served-path drift and ordinary timings.
