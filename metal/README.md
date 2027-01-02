# Text inference on Apple silicon

[Overview](../README.md) · [日本語](docs/ja.md) · [Glimmer builds](docs/build.md) · [Gemma setup](docs/gemma4.md) · [Server design](docs/source-map.md)

For muse-inference-metal v0.1.0, [check out `metal-v0.1.0`](../README.md#get-started) and run the client and Gemma quick start commands from `metal/`.

Choose a launcher and keep its Python environment separate. Both serve `/health`, `/v1/models` and `/v1/chat/completions` through the same pinned muse-inference rc7 HTTP implementation. Stop the active server before switching models.

| | Glimmer 1.5 30B | Gemma 4 31B IT |
|---|---|---|
| Launcher | `glimmer.py` | `gemma4.py` |
| Local server | `127.0.0.1:18761` | `127.0.0.1:18762` |
| Options | `--variant exact` or `turbo` | `--profile standard` (default) or `turbo` |
| Inputs | [ExecuTorch export](model.lock.json) | [MLX target and BF16 Assistant](optimizations/gemma4/models.lock.json) |
| Execution | Native batching worker | One serialized MLX worker with a bounded queue |
| Performance | [Charts](../README.md#glimmer-performance) · [Glimmer benchmarks](docs/performance.md) | [Same weights](docs/gemma4-servers.md) · [Fastest tested](docs/gemma4-servers.md#fastest-measured-configurations) · [In-process measurements](docs/gemma4-results.md) |

## One text client for both models

With either server running, use [the same Python client](examples/text_chat.py) in either locked environment. It reads `/health` and `/v1/models`, then calls `muse_inference.Client.chat`. Choose the port of the **one** running server. The reply goes to stdout. The model ID, stop reason and total token count go to stderr.

```sh
# Gemma
python examples/text_chat.py --port 18762 "Explain the colour of the sky in two sentences."
# Glimmer
python examples/text_chat.py --port 18761 "Explain the colour of the sky in two sentences."
```

For streaming and full conversations, see the [Gemma API](docs/gemma4-api.md) and [Glimmer usage](#glimmer-15-30b).

## Gemma quick start

Read the [setup guide](docs/gemma4.md) ([日本語](docs/gemma4-ja.md)) and [model terms](docs/distribution.md#gemma-models-and-tools) before downloading the standard IT checkpoint and Assistant. Use macOS 27 arm64, an 80-core M5 Ultra, the Xcode Metal Toolchain and Python 3.12. From this directory, run

```sh
python3.12 -m venv .venv-gemma4
source .venv-gemma4/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r optimizations/gemma4/requirements.lock
python -m pip check
python gemma4.py build
python gemma4.py model --download
python gemma4.py prepare
python gemma4.py check
python gemma4.py chat --prompt "朝の港を一文で描いてください。"
python gemma4.py serve
```

The commands above use **Standard** with a Japanese draft. For English or code, try `--draft full` on Standard. For **Turbo**, [calibrate the Assistant locally](docs/gemma4.md#turbo) before adding `--profile turbo` to `chat` or `serve`. [Compare profiles](docs/gemma4-results.md) · [Text chat, SSE and sessions](docs/gemma4-api.md) · [Verification](docs/gemma4-checks.md)

## Glimmer 1.5 30B

The remaining instructions use Glimmer's `.venv` and its own `requirements.lock`. [Glimmer compatibility](docs/rc7.md)

## Build

Start at the root of the checkout or the unpacked source archive. Use a path without spaces. Keep the parent directory intact.

You need a native arm64 shell, full Xcode with the Metal Toolchain, Python 3.12, Git and curl. Allow at least 30 GiB for both builds and the model. [Tested versions and setup](docs/build.md#what-you-need)

```sh
cd metal
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun --sdk macosx metal --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
python -m pip check
python glimmer.py fetch
python glimmer.py build --variant turbo
python glimmer.py check --variant turbo
```

For **Exact**, use `--variant exact` in the build, check and serve commands. Both builds can coexist. After fetching dependencies, compilation works offline. [Build outputs and troubleshooting](docs/build.md#build-outputs)

## Run a local server

Review the [model terms](docs/distribution.md#model-and-tokenizer) first. The download contains two verified files from [Meta’s INT4 Text + Vision export](model.lock.json), about 18 GB. Only text input has been tested.

```sh
python glimmer.py model --download
python glimmer.py serve --variant turbo --port 18761
```

Already have the files? Skip the download and add `--models /path/to/parent` to `serve`. The parent must contain `metal-int4-text-vision/`.

In a second terminal, send a request to the local chat endpoint.

```sh
curl -fsS http://127.0.0.1:18761/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer_1_5","messages":[{"role":"user","content":"What makes the sky blue?"}],"seed":17204,"temperature":1.0,"top_p":0.95,"top_k":64,"reasoning_effort":"low","max_tokens":1024}'
```

The server listens on IPv4 loopback without authentication. Press Ctrl-C to stop it before switching builds or running benchmarks.

## Serve multiple readers

By default the server accepts one active request and keeps one saved prefix. For eight active requests and eight saved prefixes, run

```sh
python glimmer.py serve --variant turbo --port 18761 --concurrency 8 --keep 8
```

The 1,048,576-position limit covers input and output **per session**. Memory use depends on actual input lengths and how much history readers share. [Shared and independent workloads](docs/performance.md#what-happens-without-sharing)

## Check your results

- [Exact](docs/rc7.md) targets the official rc7 server with one active slot. [Compare generated tokens or full vocabulary scores](docs/recheck.md).
- [Turbo](docs/data/history/README.md#turbo-numerics) changes attention arithmetic and speculative decoding. For reproducible comparisons, set sampling options and reasoning effort explicitly.

[License](../LICENSE) · [Notices](../NOTICE.md) · [Distribution](docs/distribution.md)
