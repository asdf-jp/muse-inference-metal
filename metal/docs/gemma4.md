# Gemma 4 31B IT on the M5 Ultra

[日本語](gemma4-ja.md) · [HTTP API](gemma4-api.md) · [Checks](gemma4-checks.md) · [Server comparison](gemma4-servers.md) · [Measurements](gemma4-results.md) · [Source map](gemma4-runtime.md) · [Glimmer](../README.md#build)

This fork runs the text model with MLX and Metal. Use `gemma4.py` for both local chat and the muse-inference rc7 server. The upstream wheel supplies the HTTP application. Gemma support, conversion, scheduling and kernels live in this tree.

## Choose a configuration

| Use | CLI flags | Assistant | Preparation |
|---|---|---|---|
| Japanese conversation, first run | `--profile standard` (default) | Japanese shortlist, W4 body and W8 head | `prepare` |
| English, code or multilingual text | `--profile standard --draft full` | Full W4 head and body | Same `prepare` |
| Try the alternative scheduler and kernels for Japanese conversation | `--profile turbo` | Locally calibrated Japanese draft | [Turbo](#turbo) |

Both profiles sample the original target over all 262,144 vocabulary entries before filtering. The shortlist limits proposals to 32,768 IDs. The target can still emit any ID allowed by its sampler. Standard is the easier starting point. Compare speed on your own text. Numerical differences can change words, length or instruction following at the same seed. Neither profile has Glimmer Exact's comparison contract.

## Install

Use a native arm64 terminal on macOS 27 with full Xcode and its [Metal Toolchain](build.md#what-you-need). The kernels require an **80-core Apple M5 Ultra** with Apple10 and NAX support. Tested with 256 GiB, macOS 27.0, Xcode 27.3 and CPython 3.12.14. Plan for roughly 25 GiB of free disk for the standard model, Assistant, drafts, environment and build, plus temporary download space. Use a separate environment from Glimmer. Run from the root of the [tagged checkout](../../README.md#get-started) or the [Metal source archive](distribution.md#source-package).

```sh
cd metal
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun --sdk macosx metal --version
python3.12 -m venv .venv-gemma4
source .venv-gemma4/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r optimizations/gemma4/requirements.lock
python -m pip check
python gemma4.py build
```

One native build serves both profiles. The internal build directory named `turbo` also contains the Standard implementation. A build checks the pinned rc7 package and installs a new generation under `.local/gemma4/`. It does not patch the wheel. Use `python gemma4.py build --verification` for the additional [development checks](gemma4-checks.md).

## Acquire and prepare

Read the [model and Assistant terms](distribution.md#gemma-models-and-tools). The [model lock](../optimizations/gemma4/models.lock.json) identifies the supported exports and every file consumed. Run the following commands from `metal/` in the active Gemma environment.

```sh
python gemma4.py model --download
python gemma4.py prepare
python gemma4.py check
```

- `model --download` fetches the pinned [standard IT 4-bit](https://huggingface.co/mlx-community/gemma-4-31b-it-4bit/tree/696d436c404745a59f30e4939a658162b0a9e57f) and [BF16 Assistant](https://huggingface.co/mlx-community/gemma-4-31B-it-assistant-bf16/tree/28e92270316e89288579ec59c17939541d9ca433) exports to `.local/gemma4/models/standard` and `.local/gemma4/models/assistant`. Their file sets total about 19.42 GB. The command verifies existing directories and leaves them intact. Omit `--download` to check local files only.
- `prepare` creates `.local/gemma4/drafts/japanese` and `full` from the original Assistant in a single command. It needs no training data. Re-running verifies existing outputs. Original checkpoints remain untouched.
- `check` verifies the active build and selected model and draft. It prints target revision, draft hash, calibration teacher, tree, context, KV type, sampling policy and native artifact hashes. The target export and the inference profile are independent choices.

Each `chat` or `serve` process also checks the full target and the selected draft as it starts. For a conversation, keep the interactive CLI or one local server open. Launching `chat --prompt` for every turn repeats this work and discards the in-memory history. The [timing notes](gemma4-results.md#loopback-http) separate this startup from a first prompt.

Already have the files? Supply `--model /path/to/target` and `--assistant /path/to/assistant` to `model`, `--assistant` to `prepare` and `--model` to `check`, `chat` and `serve`. Use the same `--drafts /path/to/exports` root for preparation and use. Keep that directory outside both inputs. Use a new directory if pins change.

## Chat

```sh
python gemma4.py chat --prompt "夏祭りのあとを短いせりふで描いて。" --seed 831
python gemma4.py chat --draft full --prompt "Explain how a sundial works." --max-tokens 256
python gemma4.py chat --system "You are a lighthouse keeper. Stay in character."
```

Type one message per line in interactive mode. `/reset` starts a new chat with the same system prompt. `/quit` or EOF exits. Replies go to stdout and settings, counts and seeds to stderr. Thinking is disabled. The defaults are temperature 0.8, top-p 0.95, top-k 0 and up to 2,048 output IDs per reply. Set `--seed` for a fixed seed on each request or omit it for a fresh random seed. The 262,144-position cap includes the full rendered conversation and requested completion. Oversized inputs fail without truncation.

## Serve

```sh
python gemma4.py serve --port 18762
```

In another terminal, query this text-only loopback service. Use the ID returned by `/v1/models`.

```sh
curl -fsS http://127.0.0.1:18762/health
curl -fsS http://127.0.0.1:18762/v1/models
curl -fsS http://127.0.0.1:18762/v1/gemma/settings
curl -fsS http://127.0.0.1:18762/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-31b-it","messages":[{"role":"user","content":"海辺の朝の挨拶を一言で。"}],"max_tokens":96,"seed":831}'
```

Send the full message history every time. A named session may reuse an exact rendered prefix. See [streaming, cancellation and cache limits](gemma4-api.md). The service has one GPU lane, a bounded queue and no authentication. Keep it on a trusted machine. Stop it with Ctrl-C before switching models or running verification.

## Turbo

The additional preparation is local and optional. It includes the two Standard exports, so a separate Standard preparation is unnecessary. For the public standard IT model, use

```sh
python gemma4.py prepare --profile turbo --calibration-model .local/gemma4/models/standard
python gemma4.py check --profile turbo
python gemma4.py chat --profile turbo --prompt "映画館の映写室から見える景色は？"
python gemma4.py serve --profile turbo
```

The command generates fictional conversations, collects supervision on fixed turns and calibrates the Assistant. Allow time and unified memory for a one-time conversion. A local run on the test M5 Ultra took about 11–12 minutes per teacher and used up to 60 GiB of process memory. No personal log, network, previous checkout or manual training step is required. The new draft appears in `drafts/turbo` only after tensor and digest checks. Interrupted preparation can be retried. Speed and acceptance depend on the target, teacher and input. `--profile turbo --draft full` is rejected because the optimized planner uses the Japanese token table and W8 head.

### Local mixed target

The optional Heretic ARA oQ4e target is **local only**. Use an authorized, matching copy. The launcher never fetches it. Keep the mixed calibration in its own draft root.

```sh
MIXED=/path/to/authorized/oq4e
OUT=.local/gemma4/mixed-drafts
python gemma4.py model --model "$MIXED"
python gemma4.py prepare --profile turbo --calibration-model "$MIXED" --drafts "$OUT"
python gemma4.py check --model "$MIXED" --profile turbo --drafts "$OUT"
python gemma4.py chat --model "$MIXED" --profile standard --drafts "$OUT"
python gemma4.py serve --model "$MIXED" --profile turbo --drafts "$OUT"
```

Use model ID `gemma-4-31b-it-oq4e` for this target. The original Turbo evaluation used the **mixed teacher** even for the standard IT target. To reproduce that pairing, select the IT target with `--profile turbo --drafts "$OUT"`. Preparing with standard IT alone creates a **different** calibrated Assistant, reported as `draft.teacher=standard`. That export is supported only on the IT target. See [teacher identities and limitations](gemma4-runtime.md#assistant-preparation).

## Troubleshooting

| Symptom | Action |
|---|---|
| Missing `current.json`, stale build or modified binary | Activate the Gemma environment and rebuild. Keep the parent source directory intact. |
| Wrong package or version | Create a new arm64 Python 3.12 venv with the Gemma lock. Glimmer has different dependencies. |
| Model or draft verification failed | Check the exact revision and filenames. Use a fresh export directory and the matching teacher. Do not bypass the hash check. |
| Transformers warns that PyTorch is unavailable | The tokenizer works without PyTorch. Inference runs on MLX. |
| Memory is tight | Reduce `--keep` and `--cache-gib` or disable retained sessions with `--keep 0`. Stop other GPU workloads. The cache budget covers retained target KV. Allow extra space for weights and in-flight requests. |
| A request exceeds the limit | Choose a smaller completion budget or explicitly start a new conversation. There is no automatic history pruning. |
