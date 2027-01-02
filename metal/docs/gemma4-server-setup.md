# Running the Gemma 4 server comparison

[Results and timing definitions](gemma4-servers.md) · [日本語](gemma4-ja.md#サーバー間の速度比較) · [Common client](#run-the-same-client)

## Environments

Use separate arm64 Python 3.12 environments for the Python servers. Use a fresh shell for each server. Keep its cache, draft and precision environment variables local to that process. The client runs in the [Gemma environment](gemma4.md#install) for all servers. Use the [published target revisions and applicable model terms](distribution.md#gemma-models-and-tools). Neither the other runtimes nor the checkpoints are bundled. Close each test server before starting the next one. The commands below run from `metal/`. Choose an unused loopback port and a fresh local directory for each launch. Set `TARGET` to the absolute path of the checkpoint, `DRAFTS` to the matching Muse draft root, and `PORT` to the chosen port.

For isolation we used separate caches for each launch. The synthetic requests include long text and some servers log them locally. Keep these files private. Use local paths for all weights. For engines that discover a model by its directory name, use a new directory called `gemma-4-31b-it` with the original JSON and Jinja files and links to the original weight shards. A different name can affect model selection.

The downloaded release files had the following SHA-256 digests.

```text
5c0991248cfff5872503d74f466d2532dd8cb7fb3670cb9be7a06d7305dadc04  mlx_lm-0.32.2-py3-none-any.whl
2483ead24e549df4f30262b856c5433b15f6e4a0330f8b024879a1f47aac410d  omlx-0.8.9-cp312-cp312-macosx_15_0_universal2.whl
de39d8ab2b93ca8b478a347bfd4dbc50ab5ba9165cdb30a8c4b175ac575c9daf  tensorfold-1.5.2-macos-arm64.tar.gz
0b5a7a9e7d3c5f90b6b2c9576d080754f7e7505b9d060b2700a7aef0d11f0770  basalt-v0.26.0-macos-arm64.tar.gz
46fe79963efffa40577b403e0b7f29a6a73b5f4841d6a21bbab48f65cdd332ce  mlxcel-macos-aarch64.zip
3c66f81d553a1727965b95798ad859924db0d38866ffb41ff2f146b4b2aee408  llama-b13865-bin-macos-arm64.tar.gz
96b50f5ee39253498aef57fd5ae76c029422df498e103646a4b5780a4f94b8c6  mlx_vlm-0.8.6-py3-none-any.whl
```

## Additional model files

Use the [original model lock](../optimizations/gemma4/models.lock.json) for the two Muse targets and BF16 Assistant. For the alternate models, the names in the table link to individual files at the tested revisions. Use [z-lab DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash/tree/eabd648301ce28583cc14757912e5e0f84e152e1) for the original DFlash comparisons. The files below identify the extra snapshots, including the alternative drafts and the Q8_0 pilot. Obtain complete MLX model directories with their configuration and tokenizer files. For GGUF, select the files listed here from their respective repositories. Review the applicable terms before downloading.

| Asset | File at the tested revision | SHA-256 |
|---|---|---|
| DFlash-2 | [`model.safetensors`](https://huggingface.co/seudonym/gemma-4-31B-it-DFlash2-MLX/blob/fbfd0da9195bd9f7c5c35f5a4be4ad87fd8802c9/model.safetensors) | `3e82ec115f31020a81a69c6145aee727996ea9d83664f6285728e6bff0dd6b0f` |
| Basalt PV | [`model-00001-of-00004.safetensors`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX/blob/95b457703ae32c3dfd760b74bde3f8e6436f4197/model-00001-of-00004.safetensors) | `2734a178f1913e0cda9fd39d67de9ebabb4e84acdaaee3f75eda3d95cfd5c06c` |
| Basalt PV | [`model-00002-of-00004.safetensors`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX/blob/95b457703ae32c3dfd760b74bde3f8e6436f4197/model-00002-of-00004.safetensors) | `2a7dc607e56fdcbd573a49b0efa023b4d94ea96595ce1ddf1f704975009d0aed` |
| Basalt PV | [`model-00003-of-00004.safetensors`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX/blob/95b457703ae32c3dfd760b74bde3f8e6436f4197/model-00003-of-00004.safetensors) | `7a0c2d2ef87e706741408b686efd8412397deaf661ec89f68b277e00ae4e51c6` |
| Basalt PV | [`model-00004-of-00004.safetensors`](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX/blob/95b457703ae32c3dfd760b74bde3f8e6436f4197/model-00004-of-00004.safetensors) | `80b0929d6da55761ba9431865f64a5dd0fc482f225a1dccc33f53026c21e81f4` |
| GGUF | [`MTP/mtp-gemma-4-31B-it-Q8_0.gguf`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/blob/c1ac76e99d5513b141e8adde7288b85c3f9c32ec/MTP/mtp-gemma-4-31B-it-Q8_0.gguf) | `5ae8b0117bed601e8924c6305bd5b0585de361d51f0e77091bcb4252cf1f27de` |
| GGUF | [`gemma-4-31B-it-Q4_0.gguf`](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/blob/c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-Q4_0.gguf) | `5c558b9b009e3ee69bde43e2b98a45d1f5afd316b9fbf447edd2ad4945a187bc` |
| Assistant F16 | [`gemma-4-31B-it-assistant.F16.gguf`](https://huggingface.co/AtomicChat/gemma-4-31B-it-assistant-GGUF/blob/53431ae9339f81e3aca3933ee874fcd4e625e6bb/gemma-4-31B-it-assistant.F16.gguf) | `d20d7dee4fadf58451022188270661e366f47b84365cdd70737ab48bd32251d5` |
| Heretic Q8_0 pilot | [`gemma-4-31b-it-heretic-ara.Q8_0.gguf`](https://huggingface.co/mradermacher/gemma-4-31b-it-heretic-ara-GGUF/blob/015c618ac08ebaa8d7ef4a56d128d12175783b5e/gemma-4-31b-it-heretic-ara.Q8_0.gguf) | `042bcad658117f2ae11f92f68f4714367aed0a711693d94dfee3752a17434b3d` |

Use `shasum -a 256` to check the downloaded files. Set `HF_HUB_OFFLINE=1` once the required files are available. During timing use only the local checkpoints. No model, app or license is provided by this repository.

## Launch one server

**Muse.** Use `standard` or `turbo`. Follow [the local preparation steps](gemma4.md#acquire-and-prepare) and [calibration steps](gemma4.md#turbo) first. Use `gemma-4-31b-it` on IT and `gemma-4-31b-it-oq4e` on oQ4e as the client model ID.

```sh
python gemma4.py serve --model "$TARGET" --drafts "$DRAFTS" --profile standard --port "$PORT"
```

**MLX-LM.** Use `default_model` as the client model ID. The benchmark used the 0.32.2 wheel with Transformers 5.17.0. The sampling seed selects the [single-request path](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/server.py#L762-L784) in this version. The command below reproduces the run. This wheel prints a deprecation notice for module invocation and also provides the `mlx_lm.server` executable.

```sh
python -m pip install "mlx==0.33.0" "mlx-lm==0.32.2" "transformers==5.17.0" "tokenizers==0.23.3"
python -m mlx_lm.server --model "$TARGET" --host 127.0.0.1 --port "$PORT" \
  --chat-template-args '{"enable_thinking":false}' --prompt-cache-size 10 --max-tokens 2048
```

For `mlx-lm-a8` set `MLX_ENABLE_INT8_QMM=1` in the server environment and add `--prefill-step-size 4096`. This requests both changes together. MLX decides which multiplications use INT8.

**oMLX.** Install the [CPython 3.12 wheel](https://github.com/jundot/omlx/releases/download/v0.8.9/omlx-0.8.9-cp312-cp312-macosx_15_0_universal2.whl) with its pinned dependencies and Transformers 5.25.1. Use `gemma-4-31b-it` as the client model ID. Set `ENGINE` below and use the same value for the client. For a draft run, export `ASSISTANT`, `DFLASH` or `DFLASH2` with the absolute path to the corresponding local checkpoint. Use the original BF16 Assistant here. The 2 GB SSD limit stays inactive in RAM-only mode.

| Engine argument | Model selection | Cache limit |
|---|---|---|
| `omlx` | Text | 24 GB |
| `omlx-text` | Text | 48 GB |
| `omlx-vlm` | Auto | 48 GB |
| `omlx-assistant` | Auto + Assistant | 48 GB |
| `omlx-dflash` | Auto + DFlash | 48 GB |
| `omlx-dflash2` | Auto + DFlash-2 | 48 GB |
| `omlx-assistant2` | Auto + Assistant, block 2 | 48 GB |
| `omlx-assistant3` | Auto + Assistant, block 3 | 48 GB |

```sh
ENGINE=omlx-vlm
BASE=$(mktemp -d)
export OMLX_BASE_PATH="$BASE/state" OMLX_HOT_CACHE_ONLY=1 OMLX_CACHE_ENABLED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python - "$ENGINE" "$TARGET" "$BASE" <<'PY'
import json, os, shutil, sys
from pathlib import Path
engine, target, base = sys.argv[1:]
name = "gemma-4-31b-it"
state = Path(base) / "state"
state.mkdir()
model = Path(base) / "models" / name
model.mkdir(parents=True)
for source in Path(target).resolve().iterdir():
    if source.suffix == ".safetensors":
        (model / source.name).symlink_to(source)
    elif source.suffix in {".json", ".jinja"} or source.name == "README.md":
        shutil.copyfile(source, model / source.name)
options = dict(max_context_window=65536, max_tokens=2048, enable_thinking=False,
               temperature=0.8, top_p=0.95, top_k=0, min_p=0, repetition_penalty=1.0, presence_penalty=0.0)
if engine in ("omlx", "omlx-text"):
    options.update(model_type_override="llm")
elif engine == "omlx-assistant":
    options.update(vlm_mtp_enabled=True, vlm_mtp_draft_model=os.environ["ASSISTANT"])
elif engine == "omlx-dflash":
    options.update(dflash_enabled=True, dflash_draft_model=os.environ["DFLASH"])
elif engine == "omlx-dflash2":
    options.update(dflash_enabled=True, dflash_draft_model=os.environ["DFLASH2"],
                   dflash_draft_quant_enabled=True, dflash_draft_quant_weight_bits=4,
                   dflash_draft_quant_group_size=64, dflash_block_size=8,
                   dflash_verify_mode="adaptive", mtp_enabled=False)
elif engine == "omlx-assistant2":
    options.update(vlm_mtp_enabled=True, vlm_mtp_draft_model=os.environ["ASSISTANT"],
                   vlm_mtp_draft_block_size=2)
elif engine == "omlx-assistant3":
    options.update(vlm_mtp_enabled=True, vlm_mtp_draft_model=os.environ["ASSISTANT"],
                   vlm_mtp_draft_block_size=3)
elif engine != "omlx-vlm":
    raise ValueError(engine)
(state / "model_settings.json").write_text(json.dumps(dict(version=4, models={name: options})))
PY
HOT=48GB
if [ "$ENGINE" = omlx ]; then HOT=24GB; fi
omlx serve --base-path "$OMLX_BASE_PATH" --model-dir "$BASE/models" \
  --host 127.0.0.1 --port "$PORT" --max-concurrent-requests 1 --memory-guard balanced \
  --no-hf-cache --hot-cache-max-size "$HOT" --paged-ssd-cache-max-size 2GB
```

Wait for model readiness. Check the server log for `hot-cache-only mode enabled`. In the Assistant test, confirm `vlm_mtp stats`. In the DFlash test, look for `DFlash drafter attached` and `MTP path activated`. DFlash-2 must report `kind=dflash2` and 47 quantized linear layers. Adaptive DFlash can suspend speculation partway through a reply. The model and configuration matched the pinned DFlash-2 snapshot. Its checksum list had a stale entry for the model card only.

**TensorFold.** Unpack the [macOS arm64 archive](https://github.com/ashhart/TensorFold/releases/download/v1.5.2/tensorfold-1.5.2-macos-arm64.tar.gz) and set `TF` to its top directory. Use `gemma-4-31b-it` as the client model ID for either target. For the DFlash run, append `--drafter "$DFLASH"` with the path to the drafter revision listed above. For `tensorfold-direct` use `--no-drafts` with no draft path.

```sh
"$TF/bin/tensorfold-native" serve "$TARGET" --name gemma-4-31b-it \
  --host 127.0.0.1 --port "$PORT" --context 65536 --max-tokens 2048 --parallel 1 \
  --no-thinking --temperature 0.8 --top-p 0.95 --top-k 0 --min-p 0 \
  --no-pull --no-update-check --prompt-cache-gib 24
```

**mlxcel.** Use the macOS arm64 binary from [v0.10.0-rc.1](https://github.com/lablup/mlxcel/releases/tag/v0.10.0-rc.1). Set `MLXCEL` to the absolute path of `mlxcel-server`. Use `gemma-4-31b-it` as the client model ID. The matched run uses the batched server at concurrency one and leaves MTP off. For `mlxcel-kv8` add `--kv-cache-mode int8`. Confirm ten applied layers in the startup log. Check the sampler line in the log for 0.8, 0 and 0.95. The server's own prefill and generation timings use [different boundaries](https://github.com/lablup/mlxcel/blob/v0.10.0-rc.1/docs/benchmarks.md) from the client.

```sh
"$MLXCEL" --model "$TARGET" --alias gemma-4-31b-it --offline --host 127.0.0.1 --port "$PORT" \
  --ctx-size 65536 --parallel 1 --max-batch-prefill 1 --prompt-cache-capacity-bytes 25769803776 \
  --chat-template-kwargs '{"enable_thinking":false,"preserve_thinking":false}'
```

**Basalt.** Use [0.26.0 for Apple Silicon](https://github.com/goodmai/basalt/releases/tag/v0.26.0) and set `BASALT` to its executable. Start from an empty model cache so automatic draft discovery cannot pick up another checkpoint. For `basalt`, point `WEIGHTS` to `TARGET`, with the directory name `gemma-4-31b-it`. For `basalt-pv`, point `WEIGHTS` to [PV-MACaQ](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX). Use `gemma-4-31b-it` as the model ID for the original files and `gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX` for the specialized weights. The server logs include local prompts unless you select `--session-log meta`. For `basalt-row` add `--experimental-kv-shared-row`. For `basalt-none` add `--no-speculative`. For the original target each flag is tested on its own. For `basalt-pv` use the alternate checkpoint without these flags. For PV variants combine the options indicated by the engine suffixes. `q3` selects `--experimental-q3-kernel`, `row` selects `--experimental-kv-shared-row` and `none` selects `--no-speculative`. For `q3` check that the launch log reports 180 MACaQ 3-bit modules. For `row` check for ten shared global layers.

```sh
BASE=$(mktemp -d)
export BASALT_HOME="$BASE/basalt" HF_HOME="$BASE/hf" HF_HUB_OFFLINE=1
"$BASALT" serve --model-path "$WEIGHTS" --rest --host 127.0.0.1 --port "$PORT" \
  --max-concurrent 1 --pin-model --no-cloud-fallback --no-model-probe \
  --prompt-cache-mb 24576 --cache-message-boundary --prompt-cache-disk-mb 0 \
  --prompt-cache-dir "$BASE/prompt" --session-log-dir "$BASE/sessions"
```

**MLX-VLM.** Install [0.8.6](https://pypi.org/project/mlx-vlm/0.8.6/) in its own environment. Set `ASSISTANT` to the original BF16 Assistant directory. For `mlx-vlm` omit all the draft arguments, for `mlx-vlm-mtp` use the command below, and for `mlx-vlm-block` append `--verify-block`. Use the absolute path `TARGET` as the model ID. Start the server with Python from the MLX-VLM environment and the client with Python from the Muse Gemma environment.

```sh
python -m pip install "mlx-vlm==0.8.6" "mlx==0.33.0" "mlx-audio==0.6.13" \
  "transformers==5.25.1" "tokenizers==0.23.3" "numpy==2.6.0"
export APC_CHECKPOINT_GUARD_TOKENS=4 APC_CHECKPOINT_INTERVAL_TOKENS=0
export APC_ENABLED=1 APC_DISK_ENABLED=0 APC_MEMORY_MAX_GB=32 APC_BLOCK_SIZE=256 APC_NUM_BLOCKS=512
python checks/gemma4/serve_mlx_vlm.py --model "$TARGET" --host 127.0.0.1 --port "$PORT" \
  --max-tokens 2048 --max-num-seqs 1 --prefill-step-size 2048 \
  --draft-model "$ASSISTANT" --draft-kind mtp --draft-block-size 4
```

Wait for `Language model ready.` before sending the warm-up. For `mlx-vlm-mtp3` set `--draft-block-size 3` with the upstream walk. For `mlx-vlm-a8` remove the draft flags, set `MLX_ENABLE_INT8_QMM=1` and pass `--prefill-step-size 4096`.

The [local text adapter](../checks/gemma4/serve_mlx_vlm.py) changes only this process. For all MLX-VLM rows it passes a single text part to the template as a string. The list form added a space to the system text and one token to the opening. The optional block path uses the same [position-keyed target sampler](https://github.com/Neywa-Labs/mlx-vlm/blob/v0.8.6/mlx_vlm/server/generation.py) for the already drafted positions. It projects the full vocabulary together, accepts up to the first mismatch and discards unused draws. The normal path projects one position at a time. Different matrix shapes can change rounding. For a separate diagnostic run add `--audit-comparison` to compare decisions on the same hidden states and log input hashes. Leave it off for timing.

**llama.cpp.** Use the [b13865 macOS arm64 build](https://github.com/ggml-org/llama.cpp/releases/tag/b13865) with its bundled libraries. Set `LLAMA_SERVER` to `llama-server` and `GGUF` to the [IT Q4_0 file](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF). The client still uses `TARGET` for the original MLX IT tokenizer and `gemma-4-31b-it` as the model ID. Wait for `GET /health` to return HTTP 200 before the warm-up.

```sh
"$LLAMA_SERVER" --model "$GGUF" --alias gemma-4-31b-it --offline --host 127.0.0.1 --port "$PORT" \
  --parallel 1 --ctx-size 65536 --flash-attn on --n-gpu-layers all --cache-ram 24576 \
  --jinja --no-webui --chat-template-kwargs '{"enable_thinking":false}' --reasoning off \
  --temp 0.8 --top-p 0.95 --top-k 0 --min-p 0
```

For each Assistant row, set `DRAFT_GGUF` to the [F16](https://huggingface.co/AtomicChat/gemma-4-31B-it-assistant-GGUF) or [Q8_0](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/tree/c1ac76e99d5513b141e8adde7288b85c3f9c32ec/MTP) file above and `N` to the listed draft limit. Append `--spec-type draft-mtp --spec-draft-model "$DRAFT_GGUF" --spec-draft-n-max "$N"`. Apply the last column to the server command for that row. Check the draft counts in the response timings and the server's acceptance log.

| Engine | Assistant | N | Other flags |
|---|---|---:|---|
| `llama-q4` | — | — | — |
| `llama-q4-4096` | — | — | `--batch-size 4096 --ubatch-size 2048` |
| `llama-q4-8192` | — | — | `--batch-size 8192 --ubatch-size 4096` |
| `llama-q4-kv8` | — | — | `--cache-type-k q8_0 --cache-type-v q8_0` |
| `llama-q4-mtp` | F16 | 3 | — |
| `llama-q4-mtpq8` | Q8_0 | 3 | — |
| `llama-q4-mtpq8-1` | Q8_0 | 1 | — |
| `llama-q4-mtp1-prob` | F16 | 1 | `--spec-draft-sampling probabilistic` |
| `llama-q4-mtpq8-2-prob` | Q8_0 | 2 | `--spec-draft-sampling probabilistic` |
| `llama-q4-mtpq8-1-4096-prob` | Q8_0 | 1 | `--spec-draft-sampling probabilistic --batch-size 4096 --ubatch-size 2048` |
| `llama-q4-mtpq8-2-8192-prob` | Q8_0 | 2 | `--spec-draft-sampling probabilistic --batch-size 8192 --ubatch-size 4096` |

## Run the same client

In a separate terminal with the Muse Gemma environment, set `TARGET` and `PORT` to the same values and `MODEL_ID` to the ID specified for this server. Example for Muse Standard with IT and the first seed series from `metal/`.

```sh
python -m checks.gemma4.compare_servers --engine standard --model "$TARGET" \
  --model-id "$MODEL_ID" --port "$PORT" --target IT --length 32 --offset 0 \
  > standard-IT-32-0.jsonl
```

### Check one configuration

To measure just that setting, stop the server, start it again with an empty cache and repeat with a different offset and output path. Then summarize both runs.

```sh
python -m checks.gemma4.compare_servers --engine standard --model "$TARGET" \
  --model-id "$MODEL_ID" --port "$PORT" --target IT --length 32 --offset 12345 \
  > standard-IT-32-12345.jsonl
python -m results.gemma4_servers --series standard-IT-32-0.jsonl standard-IT-32-12345.jsonl
```

The command prints one JSON object. Compare `input_rate` and `visible_rate` in tok/s, `next_ms` for the median follow-up wait and `two_s` for the mean time to finish two replies. The corresponding published row is in [the same-weight table](gemma4-data/servers.csv) or [the IT variants](gemma4-data/server-variants.csv).

### Rebuild the full comparison

For another row, change `--engine`, `--target`, `--length` (in units of 1,024 tokens) and `--offset` as listed below. Use a dedicated output path for every run. The client omits reply text by default. For a private audit, add `--show` to retain answers, prefixes, usage and server timings, and capture the server log. In particular, compare `draft_n` and `draft_n_accepted` in the response timings with the llama.cpp acceptance log. Keep the raw files local. The engine argument labels the measurement and selects request fields for that server. Choose the execution settings at server launch. For both GGUF and PV-MACaQ, use the IT 32K client settings and the original IT directory for `--model`. The alternate weights belong on the server only. Use `tensorfold` with default copy proposals and `dflash` with the TensorFold DFlash drafter. Run each row at seed offsets 0 and 12345. In each group reverse engine order for the second offset. Start a new process even when only the offset changes.

| Target | Opening | Order at offset 0 |
|---|---|---|
| oQ4e | 32K | `standard tensorfold omlx turbo dflash mlx-lm omlx-text omlx-vlm omlx-assistant omlx-dflash` |
| IT | 32K | `turbo dflash mlx-lm omlx tensorfold standard omlx-text omlx-vlm omlx-assistant omlx-dflash` |
| oQ4e | 16K | `mlx-lm standard dflash tensorfold turbo omlx omlx-text omlx-vlm omlx-assistant omlx-dflash` |

The initial set above ran the offset-0 rows first, followed by IT 32K, oQ4e 32K and oQ4e 16K at offset 12345. Also run the following groups. The figures exclude qualification runs and use fresh server processes. Variants were added in stages, with each checkpoint tested while it was available locally.

| Inputs | Additional engines at offset 0 |
|---|---|
| For all three inputs in the same order as the first table | `omlx-dflash2 mlxcel basalt mlx-vlm mlx-vlm-mtp mlx-vlm-block` |
| IT at 32K | `mlx-lm-a8 omlx-assistant2 omlx-assistant3 tensorfold-direct mlx-vlm-a8 mlx-vlm-mtp3 mlxcel-kv8 basalt-row basalt-none` |
| IT at 32K | `basalt-pv basalt-pv-row basalt-pv-q3 basalt-pv-q3-row basalt-pv-none basalt-pv-q3-none basalt-pv-row-none basalt-pv-q3-row-none` |
| IT at 32K | `llama-q4 llama-q4-4096 llama-q4-8192 llama-q4-kv8 llama-q4-mtp llama-q4-mtpq8 llama-q4-mtpq8-1 llama-q4-mtp1-prob llama-q4-mtpq8-2-prob llama-q4-mtpq8-1-4096-prob llama-q4-mtpq8-2-8192-prob` |

Every JSONL file must have one warm-up followed by 30 complete turns. A failed or partial run needs a new process and a new file. Keep pilot files outside the input directory.

The first command checks the committed CSV and figures offline. To rebuild from new requests with the second command, set `RUNS` to a directory containing only the 152 JSONL files, and `CHARTS` to a new output directory.

```sh
python -m results.gemma4_servers
python -m results.gemma4_servers --runs "$RUNS"/*.jsonl --out "$CHARTS"
```
