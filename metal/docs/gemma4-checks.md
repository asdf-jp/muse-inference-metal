# Reproducing the Gemma checks

[Setup](gemma4.md) · [Runtime](gemma4-runtime.md) · [Measurements](gemma4-results.md) · [Server comparison](gemma4-servers.md#reproduce-the-comparison) · [Source package](distribution.md#source-package)

Use a clean source tree, the [separate Gemma environment](gemma4.md#install), and a prepared target and Assistant. Start in `metal/`. The tests use plain Python assertions. Leave optimization flags off. Close any model server first. Run each GPU command in a fresh process, one at a time. The long checks can take minutes and load multiple copies of the model in unified memory.

```sh
python -m pip check
python -m unittest discover -s checks/gemma4 -v
python gemma4.py build --verification
MODEL=.local/gemma4/models/standard
DRAFTS=.local/gemma4/drafts
PROFILE=standard
python gemma4.py check --model "$MODEL" --drafts "$DRAFTS" --profile "$PROFILE"
```

Repeat with `PROFILE=turbo` after [calibration](gemma4.md#turbo). For an authorized mixed checkpoint, set `MODEL` and `DRAFTS` to the two local directories from [mixed preparation](gemma4.md#local-mixed-target). Capture the JSON settings including the draft and binary digests. For full-vocabulary draft tests, select `standard` and add `--draft full` to commands that take `--profile`.

## Comparing text servers

Use [the streaming benchmark](gemma4-servers.md#reproduce-the-comparison) to compare Muse with MLX-LM, oMLX, TensorFold, mlxcel, Basalt and MLX-VLM on the same target files. A [second comparison](gemma4-servers.md#fastest-measured-configurations) adds llama.cpp and allows different weights. To check the published tables and charts on any machine with Python 3.12, run the following command from `metal/`. It reads the per-turn CSV and needs no model files, additional packages or network.

```sh
python -m results.gemma4_servers
python -m unittest checks.gemma4.test_compare_servers
```

## Live HTTP and cache checks

```sh
python -m checks.gemma4.verify_http --model "$MODEL" --drafts "$DRAFTS" --profile "$PROFILE" --cli
python -m checks.gemma4.verify_state --model "$MODEL" --drafts "$DRAFTS" --profile "$PROFILE" \
  --length 32768
```

With `--cli` the first command runs interactive chat, checks rejection of an overlong turn, continues, resets and quits before launching the server. It checks visible output, counts, cache hits and stop reasons against the same HTTP conversation. The client starts a fresh loopback server on port zero, drives the actual wire protocol with HTTPX and `muse_inference.Client`, then sends Ctrl-C with a long prompt running and a second request waiting. It verifies both shutdown responses and checks that the port is free. It checks usage, streaming, errors, same-session exclusion, queue pressure, disconnect and retry, session isolation, edits and eviction. Append `--dialogue-k 16 32` to compare two long SSE turns with ordinary JSON replays. Check `visible_sha256` against the first Japanese role in the natural benchmark. This client-side `first` time includes upload and transport. To add a real OpenAI SDK client without changing the inference environment, use a separate venv. The [optional client lock](../checks/gemma4/client.lock) uses a different version of AnyIO. Install it in its own environment.

```sh
python3.12 -m venv .local/gemma4/client
.local/gemma4/client/bin/python -m pip install --only-binary=:all: --require-hashes \
  -r checks/gemma4/client.lock
.local/gemma4/client/bin/python -m pip check
python -m checks.gemma4.verify_http --model "$MODEL" --drafts "$DRAFTS" --profile "$PROFILE" \
  --openai-python .local/gemma4/client/bin/python
```

The second check compares incremental and whole-output decoding across the pinned vocabulary, including an incomplete UTF-8 sequence. It changes rejected siblings for 8–16 verification rows and compares the selected logits, hidden state and retained KV. It exercises cancellation, replay and conversation forks. Append `--maximum-context` to `verify_state --length 32768` for the expensive 262,112-ID retrieval with 32 generated IDs. The final position must be representable and one more position must fail. A short answer alone does not test this boundary.

## Synthetic fingerprints

```sh
python -m checks.gemma4.fingerprint --model "$MODEL" --drafts "$DRAFTS" --profile "$PROFILE"
```

[Recorded digests](../checks/gemma4/fingerprints.json) are keyed by target, profile, draft and teacher. Each setting has its own expected observations on the pinned M5 Ultra system. Use `--short` to omit long prompts. The verifier processes a single tree at a time and includes the first ID and rejected rows. The output lists a digest of full score rows in FP32, one of parents and sampled IDs, and one of rendered and emitted token histories. It includes a warm-up case as a check. Timings are intentionally absent.

A mismatch calls for an investigation of inputs, build and numerical differences. Use `--observe` only to collect data without enforcing the saved hashes. No check can establish an all-input or cross-hardware guarantee.

## Independent numerical reference

MLX-LM is only used by these optional tests. Download the [pinned revision](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5) once. Keep the downloaded package outside Git. Use an empty destination. On a digest mismatch, stop and inspect the source revision.

```sh
REV=bd0c171d51c5791b9640688ae23b915cf3fdf4b5
REF=.local/gemma4/mlx-lm.tar.gz
curl -fL "https://codeload.github.com/ml-explore/mlx-lm/tar.gz/$REV" -o "$REF"
echo "77fb91d0de3ca9c5016ff1dc64231a86c897639896464fbf2a27946be4e328dd  $REF" | shasum -a 256 -c -
```

[reference.py](../checks/gemma4/reference.py) checks the same bytes before extraction, creates the package version marker normally produced at build time and uses that temporary source tree. No MLX-LM installation is necessary. To use an existing verified archive elsewhere add `--reference /path/to/mlx-lm.tar.gz`.

```sh
python -m checks.gemma4.compare --model "$MODEL" --path baseline
python -m checks.gemma4.compare --model "$MODEL" --path check
python -m checks.gemma4.profile_scores --model "$MODEL" --drafts "$DRAFTS" \
  --profile "$PROFILE" --fixed
python -m checks.gemma4.profile_scores --model "$MODEL" --drafts "$DRAFTS" \
  --profile "$PROFILE"
```

- `compare` exercises RoPE, activations and sampling. With A8 off and matching forward shapes it requires all 262,144 scores and draws to match for the tested rows, plus agreement in short continuations. The unaccelerated `baseline` build and `check` path of the production module use the same reference. The default includes an 8,192-ID document. The [reported check](gemma4-results.md#numerical-checks) adds `--long 8192 16384 32768` to both `compare` commands.
- `profile_scores --fixed` reads public synthetic continuations after computing each tree. It forces only the next history ID and checks each calculated draw against an independent CPU sampler. Without `--fixed` it traces the actual sampled path. The reference processes the same prompt and preceding target IDs. The long prompts default to two roles at 16K and 32K. For the reported Standard full runs add `--draft full --long` to both `profile_scores` commands. A bare `--long` at the end of a command skips the long cases.
- Inspect per-row and aggregate JSON. KL uses full softmax distributions from reference to target in nats. TV uses the 0.8 temperature, 0.95 nucleus and no top-k. ΔNLL is tested minus reference on the selected ID. Report top-1, the worst rows, the 99th percentile and count above 0.15 KL alongside means. A sampled continuation evaluates its own labels. Use fixed labels to compare NLL across profiles.
- A bit match on a development path does not guarantee equivalent generated text from a served profile. Observation copies scores and introduces synchronization. Use ordinary execution for timings.

## Natural generation

```sh
python -m checks.gemma4.benchmark --model "$MODEL" --drafts "$DRAFTS" \
  --profile "$PROFILE" --lengths 16 32
python -m checks.gemma4.benchmark --model "$MODEL" --drafts "$DRAFTS" \
  --profile "$PROFILE" --language japanese --lengths 32 --extra-scenes --seed-offset 12345
python -m checks.gemma4.benchmark --model "$MODEL" --drafts "$DRAFTS" \
  --profile standard --draft full --language english
```

The [examples](../checks/gemma4/examples.py) include two Japanese roles and a two-turn English monologue. `--extra-scenes` expands the Japanese set to six. Specify `--show-text` for local reading and keep the raw results private. Use offsets 0 and 12345, reverse profile order for the second run and keep hardware load comparable. Each Japanese conversation has five turns with its own prior responses. The free subset uses turns 0, 1 and 3. Turn 2 changes a detail and turn 4 asks about it and an unresolved fact. Include all replies when scoring length and instruction adherence.

The warm-up and load are excluded from turn rates. Prompt lengths include the template. Whole field notes keep the first prompt within 80 IDs of its nominal length. `first_prefill` divides total initial new IDs by the total checkpoint interval. `ttft_s` adds rendering to time through the first sampled ID. `body_s` measures first nonblank visible text from entry to the local chat adapter. `wall_s` includes text delivery and snapshot bookkeeping. Network costs are separate. Sum `decode_ids` (generated IDs after the first per turn) and divide by summed `decode_s`. The reported peak is MLX allocation in bytes during the turn. Process footprint and initialization can differ.

### Pool complete timing runs

Capture only standard output in a new directory. Keep diagnostics from dependencies on standard error. Combining the streams with `2>&1` can put a startup warning in the JSONL file and break validation. Use the same binary, target, draft, profile and workloads for every file passed to [the CSV tool](../checks/gemma4/timings.py). The examples below pool two seed offsets for one profile. For a comparison, run the second profile between those calls and keep its two files separate.

```sh
RUN=$(mktemp -d)
python -m checks.gemma4.benchmark --model "$MODEL" --drafts "$DRAFTS" \
  --profile "$PROFILE" --language japanese --lengths 32 --extra-scenes > "$RUN/first.jsonl"
python -m checks.gemma4.benchmark --model "$MODEL" --drafts "$DRAFTS" \
  --profile "$PROFILE" --language japanese --lengths 32 --extra-scenes \
  --seed-offset 12345 > "$RUN/second.jsonl"
python -m checks.gemma4.timings "$RUN/first.jsonl" "$RUN/second.jsonl"
```

The tool checks the reported turn and ID totals, rejects mixed settings or incomplete conversations, and emits aggregate columns without prompts, output text or digests. Each file contributes its full elapsed time and ID count. See [units and examples](gemma4-results.md).

## Distribution and Glimmer

Check [the Gemma wheel inventory](distribution.md#gemma-models-and-tools). Build and test Glimmer from the same source tree using [its own lock and commands](build.md). Keep the existing Exact and Turbo comparison criteria. Never copy a generated overlay, calibration file, model, virtual environment or local log into a source archive.
