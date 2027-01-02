# muse-inference-metal v0.1.0

Run **Muse Glimmer 1.5 30B** or **Gemma 4 31B IT** locally on an Apple M5 Ultra. This fork of [Meta’s muse-inference](https://github.com/meta-models/muse-inference) adds Metal optimizations for Glimmer and a text runtime for Gemma. Both use the muse-inference rc7 HTTP server and support streaming chat on loopback.

| Model | Start here | Configuration | Context | Benchmarks |
|---|---|---|---:|---|
| Muse Glimmer 1.5 30B | [English](metal/README.md#build) · [日本語](metal/docs/ja.md#ビルド) | `--variant exact` or `--variant turbo` | 1,048,576 | [Shared document](#glimmer-performance) |
| Gemma 4 31B IT | [English](metal/docs/gemma4.md) · [日本語](metal/docs/gemma4-ja.md) | `--profile standard` (default) or `--profile turbo` | 262,144 | [Japanese chat](#gemma-performance) |

Build from one checkout with a separate Python environment for each model. Download weights separately. Start one server at a time, read its model ID from `GET /v1/models` and send `POST /v1/chat/completions`. See the [shared client example](metal/examples/text_chat.py) and [supported Gemma requests](metal/docs/gemma4-api.md).

## Glimmer performance

[Benchmarks](metal/docs/performance.md) · [Output compatibility](metal/docs/rc7.md)

[![Eight simultaneous requests on a cached 512K document. Median completion time was 47.09 seconds for Meta rc6, 37.22 for Exact and 9.82 for Turbo.](metal/docs/results/overview.svg)](metal/docs/performance.md#registered-document-eight-simultaneous-questions)

**Turbo delivered a 4.74× speedup** across five matched sets of eight questions on a cached document. Including the initial read, the speedup was **2.09×**. In this [benchmark](metal/docs/performance.md), Meta **rc6** had one saved prefix slot and both variants had eight. The current build uses **rc7**.

[![Cold-cache Prefill and Decode in tok/s for Meta rc6, Exact and Turbo at 8K, 64K and 512K. At 8K, Turbo processes 3,429 input tokens/s and generates 118.4 tokens/s.](metal/docs/results/throughput.svg)](metal/docs/performance.md#one-active-reader)

[Prefill](metal/docs/protocol.md#counting-time-and-tokens) measures fresh input tokens per second up to the first nonempty response event. Decode measures output tokens per second after that event.

| Build | When to use it |
|---|---|
| **Turbo** | For faster responses, especially when several requests share a long prompt. The same seed can produce different text. |
| **Exact** | For checking agreement with Meta’s output. Use one slot on the official server and match the [prompt, settings and cache history](metal/docs/rc7.md). |

## Gemma performance

[Server comparison](metal/docs/gemma4-servers.md) · [In-process benchmarks](metal/docs/gemma4-results.md) · [Conversation review](metal/docs/gemma4-results.md#reading-the-conversations) · [Numerical checks](metal/docs/gemma4-results.md#numerical-checks)

### Same target weights

[![One oQ4e 32K target. Opening rate, visible output and time to resume. Selected reply rates in tok/s. MLX-LM 33.54, oMLX auto (VLM) 24.77, oMLX + DFlash-2 24.50, TensorFold 22.65, mlxcel 24.06, Basalt 23.49, MLX-VLM 29.61, Muse Standard 85.85, Muse Turbo 92.19.](metal/docs/gemma4-data/server-same.svg)](metal/docs/gemma4-servers.md#same-target-weights)

With the same **Heretic ARA oQ4e** weights, reading a 32K conversation and finishing two Japanese replies took **13.72 s with Muse Standard and 13.41 s with Muse Turbo** on average. Of the other settings, MLX-VLM without a draft finished the two replies soonest at **29.89 s**. Reusing history strongly affects how long you wait between turns. See [time to first text and completion](metal/docs/gemma4-servers.md#waiting-for-replies) and [all three inputs](metal/docs/gemma4-servers.md#input-and-output-rates).

### Fastest measured configurations

[![Fastest measured reply rates per runtime on IT at 32K, in tok/s. Muse Turbo 93.90, MLX-LM 35.48, llama.cpp Q4_0 · batch 8K 34.20, MLX-VLM · A8, step 4K 31.07, oMLX Assistant · block 2 29.06, Basalt PV · Q3, row, direct 26.64, mlxcel 24.81, TensorFold · direct 23.41.](metal/docs/gemma4-data/server-fastest.svg)](metal/docs/gemma4-servers.md#fastest-measured-configurations)

On the **standard IT model at 32K**, we selected one configuration per runtime by visible reply speed across 60 replies. Input and waiting time come from that same configuration. Basalt uses PV-MACaQ and llama.cpp uses GGUF Q4_0. The other winners use the original MLX 4-bit weights. See [weights, drafts and output checks](metal/docs/gemma4-servers.md#fastest-measured-configurations).

Both charts use one active HTTP chat, six Japanese roles, two seed series and five turns. **Input** measures the opening prompt through the first visible text. **Reply** counts text streamed after that first burst. **Follow-up** is the median wait for text on later turns.

| Profile | When to use it |
|---|---|
| **Standard** | Start here. For English and code, try `--draft full` to let the Assistant propose from the full vocabulary. |
| **Turbo** | For faster Japanese dialogue after [local Assistant calibration](metal/docs/gemma4.md#turbo). Check how well it follows instructions and remembers earlier turns. |

Neither Gemma profile guarantees identical output to another implementation. In a [blinded AI review](metal/docs/gemma4-results.md#reading-the-conversations) of the 12 oQ4e 32K Muse conversation pairs, the reviewer flagged 3 of 60 Standard replies and 9 of 60 Turbo replies.

## Get started

The Git tag [`metal-v0.1.0`](https://github.com/asdf-jp/muse-inference-metal/tree/metal-v0.1.0) identifies this fork’s first versioned source release. Both launchers use Meta’s `muse-inference` Python package at `0.1.0rc7`.

```sh
git clone --branch metal-v0.1.0 --single-branch https://github.com/asdf-jp/muse-inference-metal.git
cd muse-inference-metal
```

Tested with text on an 80-core M5 Ultra with 256 GiB, macOS 27.0, Xcode 27.3 and Python 3.12.

- **Glimmer** — [Build with `glimmer.py`](metal/docs/build.md), then [download the official INT4 weights and send a request](metal/README.md#run-a-local-server).
- **Gemma** — [Build with `gemma4.py`](metal/docs/gemma4.md#install), [prepare the model and Assistant](metal/docs/gemma4.md#acquire-and-prepare), then [chat](metal/docs/gemma4.md#chat) or [start the server](metal/docs/gemma4.md#serve).

[Source layout](metal/docs/source-map.md) · [Glimmer benchmarks](metal/docs/protocol.md) · [Glimmer checks](metal/docs/recheck.md) · [Gemma benchmarks and checks](metal/docs/gemma4-checks.md)

© 2026 ASDF Inc. · [Apache-2.0](LICENSE) · [Notices](NOTICE.md) · [Model and third-party terms](metal/docs/distribution.md)
