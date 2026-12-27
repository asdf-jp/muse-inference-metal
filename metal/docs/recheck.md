# Rechecking Exact

> Live commands use the [rc7 reference](rc7.md). The [archived results](compatibility.md) and expected negative controls below refer to rc6.

[What was measured](compatibility.md) · [Installation](build.md) · [Evidence and units](data/compatibility/README.md)

Run from `metal/` in the activated Python 3.12 environment. The GPU tests require the official model and a built Exact worker. Turbo is optional for the 23-request test. Each command uses a **new output directory** and runs one worker at a time on a random loopback port. Use `--work` and `--models` consistently if you changed the defaults. Stop any manual server before the checks. The sample paths below assume the default `.local` workspace.

## Optional frontend regression check

The upstream Glimmer serving tests send requests through the selected package with a simulated worker. This checks the bundled and external templates, effort selection and request handling without a GPU or model. Install pytest in a separate directory to keep the build environment unchanged.

```sh
python -m pip install --only-binary=:all: --target .local/test-deps pytest==9.2.0
python verify_serving.py --variant official
python verify_serving.py --variant exact
python verify_serving.py --variant turbo
```

Run each command in a fresh process. A path printed as `Frontend` identifies the package under test. Use the checks below for real generation.

## 1. Check the saved results without a model

```sh
# Standard library, reads the exported records
python -S verify_compatibility.py
python -S -m results.boundary

# Pinned tokenizer required. No inference. Reconstruct all 306 historical requests.
python -m bench.archive
python -m unittest discover -s tests -v
```

The first command checks counts, worker identities, pairs, positions, digest consistency and known counterexamples. To compare by hand, pass `--out` with a new file and compare it with [summary.csv](data/compatibility/summary.csv). The second rebuilds the scheduler figure in memory and checks it against [blocks.svg](data/compatibility/blocks.svg). Use `--out` to write it to a new file. The third regenerates the serialized HTTP payloads and verifies each SHA-256. None of these commands regenerates scores.

After [running and collecting a complete timed campaign](protocol.md#run-the-workload), use the raw arrays from those runs to compute the first different ID for each matched eight-slot pair. This file contains digests and offsets only.

```sh
python -S verify_compatibility.py --runs .local/runs/all \
  --requests .local/export/requests.csv --out .local/differences.csv
```

## 2. Use ordinary workers

```sh
# Five requests plus the two 128K checks
python regress.py --variant exact --cap 1 --long --out .local/checks/reference

# All four low-effort sections at one slot
python replay_low.py --out .local/checks/low
# Alternatively include the Turbo control, or choose a section
python replay_low.py --include-turbo --section tools --out .local/checks/tools

# Known negative control. Expect a nonzero exit with this data set.
python regress.py --variant exact --cap 8 --out .local/checks/slots
```

`regress.py` checks both workers at the supplied active and saved slot count. Look at each entry of `diff.json`. Use the last command separately from any script that aborts on error. A startup or data error is not a successful negative control. The expected negative result is ten completed pairs and ten ID mismatches. `replay_low.py` runs fresh workers for each of `ja`, `en`, `rp`, `tools` and preserves order **within** a section. It checks ID sequences and response fields against the installed rc7 worker and checks the archived digests. The Turbo control must reproduce its own archive. Its IDs may differ from rc7. The mock tools are never called.

## 3. Inspect the full vocabulary

```sh
python verify_scores.py build --jobs 8
python verify_scores.py run --suite single --out .local/checks/one
python verify_scores.py run --suite boundary --out .local/checks/blocks
python verify_scores.py run --suite serial --out .local/checks/serial
python verify_scores.py run --suite independent --out .local/checks/independent
python verify_scores.py run --suite shared --k 8 --out .local/checks/shared-8
python verify_scores.py run --suite shared --k 64 --out .local/checks/shared-64
python verify_scores.py run --suite shared --k 512 --out .local/checks/shared-512
```

The bridge test compares eight simultaneous requests with a serial run. It returned a nonzero status on rc6 even with a single decode reservation. Run it separately and check that all requests completed before interpreting mismatches.

```sh
python verify_scores.py run --suite bridge --out .local/checks/slots-bridge
```

After verifying that the bridge run completed, compare the target call sizes across the three controls. The two eight-reader tests differ in HTTP scheduling. The `serial` experiment submits the same questions one at a time. The `bridge` experiment submits them together.

```sh
python -m bench.packing --out .local/calls.csv --order .local/order.csv --same-cap .local/checks/slots \
  .local/checks/blocks .local/checks/slots-bridge .local/checks/serial
```

The build command uses the same archive pins as `glimmer.py`. It creates separate `test-reference` and `test-exact` generations. They cannot be served via `glimmer.py serve`. Each run starts with the ordinary Meta wheel at one slot. [The plan](../bench/verify.py) records the actual slot, prefix storage and context settings. The three scheduler controls include extra workers. They compare the default eight-slot launch with [explicit overrides of the native decode limit](../bench/slot_control.py). These overrides are diagnostic. They are absent from the primary timing series.

- `ordinary.csv` has one row per free response per worker. Compare against `rc1`. Check request and template hashes, prefix reuse, the first differing ID, response fields and termination.
- `fixed.csv` reports **committed target draws**. For each new fixed history, both observers record the target draw and all scores before replacing the ID with the one from free rc7. The reference observer itself must reproduce the wheel's draw at each position. The comparison checks every raw byte with no tolerance. It rejects missing or extra rows, nonfinite values, incorrect forced IDs, gaps and duplicate positions.
- `summary.json` names the worker hashes and any failed panels. For `bridge`, the saved diagnostic reported `rc8-d1`, `rc8-d1-trace` and a first-divergence mismatch in `rc8-d8-trace`. Arrival order can vary. See [the analysis](compatibility.md) before interpreting this control. The Exact comparison must pass independently. A failed run is never a new baseline.

## 4. Replay the historical xhigh panels

Choose **one trial ID** from [legacy.csv](data/compatibility/legacy.csv). For example, these test the end of verification blocks and four clients sharing an 8K prompt.

```sh
python verify_scores.py run --suite archive --trial vxedge --out .local/checks/old-vxedge
python verify_scores.py run --suite archive --trial vxs4 --out .local/checks/old-vxs4
```

For the complete historical set, run the following **instead**. This is a several-hour validation on the tested machine. Every trial starts fresh and has its own reference. Do not run the loop in parallel.

```sh
set -e
for t in vxedge vxedits vxmodes vxp3 vxs4 vxi8 vx8j vx8e vx32 vxs8 vxs16 \
         vxi4 vxi16 vxseeds vxp1 vxp2 vxp0 vxp0retry vxl4 vxl8 vxl16 \
         vx128 vx256 vx512 vx1m
do
  python verify_scores.py run --suite archive --trial "$t" --out ".local/checks/restore-$t"
done
```

The plan retains the recorded date, input bytes, cache order and per-request settings. In the independent and sibling waves the Exact clients use the original 18 ms request spacing. The reference is serial. GPU scheduling and host timing may still vary. `history_check.csv` under each trace worker checks the current reference IDs and the chain of per-position score hashes against those stored for that trial. The current comparison itself uses raw bytes.

## Resource use and diagnosis

Each row occupies 808,192 bytes per observer. A 2,560-position case can use about 3.85 GiB of score scratch for the pair, plus space for logs and application caches. The largest historical replay has 17,110 positions, about 25.8 GiB of score scratch. Keep at least another 18 GiB free. The runner checks free space before each observed worker. It compares one row at a time, removes the temporary score files after comparison and retains per-position hashes locally. Raw worker logs include generated IDs. Do not distribute the working directory.

If results change, first check the wheel, native worker, Metal library, context, cache order, scheduler caps, seed and actual rendered prompt. `server.json` records the child command and `wire.jsonl` records the effective sampling and prompt digest. Keep those files local. Confirm that the same input blocks and teacher IDs were actually compared. A different first score can leave the first several draws unchanged. Never resolve a mismatch by widening a tolerance or substituting a different reference.
