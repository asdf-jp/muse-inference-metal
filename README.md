# muse-inference-metal

Run **Muse Glimmer 1.5 30B** locally on Apple silicon. This fork of [Meta’s muse-inference](https://github.com/meta-models/muse-inference) tunes Metal kernels and shared prompt caching for the **M5 Ultra**.

[Get started](metal/README.md) · [日本語](metal/docs/ja.md) · [Benchmarks](metal/docs/performance.md) · [Output compatibility](metal/docs/rc7.md)

[![Eight simultaneous requests on a cached 512K document. Median completion time was 47.09 seconds for Meta rc6, 37.22 for Exact and 9.82 for Turbo.](metal/docs/results/overview.svg)](metal/docs/performance.md#registered-document-eight-simultaneous-questions)

**Turbo delivered a 4.74× speedup** across five matched sets of eight questions on a cached document. Including the initial read, the speedup was **2.09×**. In this [benchmark](metal/docs/performance.md), Meta **rc6** had one saved prefix slot and both variants had eight. The current build uses **rc7**.

[![Cold-cache Prefill and Decode in tok/s for Meta rc6, Exact and Turbo at 8K, 64K and 512K. At 8K, Turbo processes 3,429 input tokens/s and generates 118.4 tokens/s.](metal/docs/results/throughput.svg)](metal/docs/performance.md#one-active-reader)

[Prefill](metal/docs/protocol.md#counting-time-and-tokens) measures fresh input tokens per second up to the first nonempty response event. Decode measures output tokens per second after that event.

| Build | When to use it |
|---|---|
| **Turbo** | For faster responses, especially when several requests share a long prompt. The same seed can produce different text. |
| **Exact** | For checking agreement with Meta’s output. Use one slot on the official server and match the [prompt, settings and cache history](metal/docs/rc7.md). |

## Get started

Use the `main` branch or the source archive. Tested with text on an 80-core M5 Ultra with 256 GiB, macOS 27.0, Xcode 27.3 and Python 3.12.

1. [Install the Metal Toolchain and build](metal/docs/build.md) with `--variant turbo` or `--variant exact`.
2. [Download the model and send a request](metal/README.md#run-a-local-server). The official INT4 weights are distributed separately.

[Source layout](metal/docs/source-map.md) · [Reproduce the benchmarks](metal/docs/protocol.md) · [Verify outputs](metal/docs/recheck.md)

© 2026 ASDF Inc. · [Apache-2.0](LICENSE) · [Notices](NOTICE.md) · [Model and third-party terms](metal/docs/distribution.md)
