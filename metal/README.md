# Glimmer on Apple silicon

[Overview](../README.md) · [日本語](docs/ja.md) · [Build requirements](docs/build.md) · [Benchmarks](docs/performance.md) · [Compatibility](docs/rc7.md)

## Build

Start at the root of the `main` branch or the unpacked source archive. Use a path without spaces. Keep the parent directory intact.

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
