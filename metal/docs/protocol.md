# Measurement protocol

> The included timings compare **Meta rc6**, Exact and Turbo. Fresh runs use [rc7](rc7.md). The report reads the official worker hash to label each comparison.

[Results](performance.md) · [All tables](results/README.md) · [Source CSVs](data/README.md) · [Reproduction](#run-the-workload)

## What these tests measure

One Mac Studio, M5 Ultra with 80 GPU cores and 256 GiB of unified memory. See the [toolchain](build.md) and [benchmark manifests](data/builds.json). All engines use the same [official INT4 Text + Vision files](../model.lock.json) and receive text only. The control is the unmodified macOS arm64 `muse-inference==0.1.0rc6` wheel, including its native binary and Metal library. The other two are normal release-mode local builds. Neither has a native score recorder. Each trial uses a fresh server and one worker, on a new ephemeral IPv4 loopback port. At most one benchmark worker runs at a time.

All public performance runs launch with max sessions, max in-flight requests and max decode sequences set to 8. **C=1** here means one active client on that server. For agreement with the official worker launched with one slot, see [compatibility](compatibility.md). Every request sets `reasoning_effort=low`, temperature 1, top_p 0.95 and top_k 64. The rendered prompt must include `Reasoning strength: 8.`. The request contains a fixed date of 2026-12-22. The seed is explicit. The worker is launched with DFlash enabled and seven proposals requested. Each build keeps its native verification policy. In particular, Turbo can change the proposal count and use trees or lookup.

Turbo keeps the original BF16 history and can additionally cache converted INT8 data for eligible immutable spans. It can use INT8 QK and AV for parts of long prefill, and INT8 K/V and integer products for eligible long-history decode. BF16 handles append data and ineligible regions. The exact kernel choice depends on shape, active rows and span length. No stock Q4 KV option is set. The two custom variants differ in several ways. This comparison measures their combined effects.

### Settings that differ

| Worker | Inputs | Context limit | Active / saved / temporary capture | Save on prompt end | Clients |
|---|---|---:|---:|---|---|
| Meta rc6 | 8K, 64K, role play | 327,680 | 8 / 8 / 8 | every | anonymous |
| Meta rc6 | 512K | 786,432 | 8 / 1 / 1 | initial | anonymous owner, 8 session IDs |
| Exact, Turbo | 8K, 64K, role play | 1,048,576 | 8 / 8 / 8 | every | anonymous |
| Exact, Turbo | 512K | 1,048,576 | 8 / 8 / 8 | every | anonymous owner, 8 session IDs for the main comparison |

The normal command-line value of zero for temporary capture means automatic allocation. Here it resolves to eight. See the pinned ExecuTorch [slot count](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/extension/llm/serving/serving_runtime.h#L105-L116) and [worker setup](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/runtime/runners/batching_bootstrap.cpp#L280-L292).

At eight active slots, eight saved prefixes and eight captures, the rc6 startup check multiplies **24 × limit × 512 bytes**. Its single-array bound is 4 GiB. Even 524,288 input positions plus 256 outputs would require about 6.003 GiB by this calculation. The [recorded startup probes](data/history/probes.csv) failed at 1,048,576 and 524,544 and succeeded at 327,680. The long-context experiment passes with 10 × 786,432 × 512 bytes, or 3.75 GiB. This is a size check, separate from actual physical memory. See the upstream [executor](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/runtime/mlx_executor.cpp#L220), [cache](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/backends/mlx/runtime/MLXSequenceCache.h#L211) and [limit](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/backends/mlx/runtime/MLXExecutor.h#L715).

At 512K only, a [small launcher](../bench/one_capture.py) calls the installed rc6 serving APIs with an option unavailable in its top-level CLI. It uses the vendor template, adapter, native worker and library. The eight live session IDs permit personal replays despite the single shared save slot. The other engines can also store multiple global prefixes. Equal hit counts do not imply equal restoration cost or equal memory use.

## Inputs and sequence

K always means 1,024 positions **per request**, including template tokens. [Fixtures](../bench/fixtures.py) generate English voyage logs and Japanese dialogue. [Schedule](../bench/schedule.py) rotates runtime order and executes the same conditions serially. All timed fixed-length client requests use `ignore_eos=true` and 256 generated IDs. The one-output registration is a separate charge. No inference warm-up. The OS file cache and GPU driver caches are left as found.

| Phase | Requests | Prior state | What changes |
|---|---:|---|---|
| first | 1 | new worker | One 256-output read of the whole document. One seed per trial. |
| repeat | 1 | same worker after first | Same text, seed increased by 103. One fresh input position. |
| register | 1 | separate fresh worker at 512K | One output to register that same document. Identical owner seed for each registration. |
| shared | 8 | 8K and 64K after first and repeat, 512K after register | One long prefix. Each question changes the end. Eight new questions per set, 13 fresh positions each. |
| independent | 8 | fresh worker | Eight distinct documents diverge from their first content character. Same questions and seeds as the matching shared set. Zero cache hits required. |
| personal | 8 | immediately after independent | Each person repeats their own exact input and seed. One fresh position each. |
| shared_anon | 8 | Exact and Turbo at 512K after first and repeat | Additional control with anonymous sessions and a different owner procedure. |
| rp | 1 per scene | one fresh worker per set of four | [Four authored Japanese scenes](../bench/roleplay.py) × three seed sets, EOS enabled and a 16,384-token limit. |

Common-document waves use the same base material across trials at each length. Five sets give 40 different question endings and 40 different seeds. For the independent workloads the underlying logs also change by trial. The long independent group and its replay have just one new observation per runtime. No historical sample is pooled with new launches. Each request is aligned by run, group, user index and seed. Rendered prompt hashes, request bytes, strength and sampling parameters are checked. Group starts synchronize separate preconnected clients through an async gate. A new worker load and request construction happen outside the timer. The first inference includes JIT costs, cache lookup, tokenization, queuing and loopback streaming.

The registration-inclusive cost adds the owner window and the matching shared window. It excludes a test replay, idle gaps, startup and model loading. For 8K and 64K the owner generates 256 tokens. For the main 512K series **all three owners generate one token**. Charging 256 instead at 512K adds a separate single-reader run at the same trial index. That sum is a counterfactual billing comparison. It cannot replicate changes in later cache state. The extra anonymous trials show one other setup. A charge of 2,048 outputs excludes any output used to register the source.

### Data quality

One role-play attempt stopped when the effort marker fell outside the scan window. Only the complete rerun counts. Three fixed-length outputs ended mid-header. Their partial headers count as framing tokens and contribute to throughput.

[Benchmark builds](data/builds.json) · [Client hashes](data/harness.json) · [Validation records](data/compatibility/README.md)

### Counting time and tokens

`W` is the time from the common gate to the end of the last response, including the final SSE messages. `F_i`, `B_i` and `E_i` are first nonempty event, first visible answer and completion for reader i, measured from the same gate. `G_i` counts generated IDs and `N_i` counts newly processed input IDs, as reported by the worker and cross-checked against HTTP. These counters come from observations of the Python worker client with [sys.monitoring](../bench/observer.py). Recording overhead is included. No inference code is replaced.

| Quantity | Calculation |
|---|---|
| TTFT | min, arithmetic mean and max of `F_i`. Reasoning can arrive first. An SSE event can contain more than one ID. |
| First answer | mean of available `B_i` within a group. A missing body stays missing, including forced stops during reasoning. Exclude one-token setup replies. |
| Effective prefill | `sum(N_i) / max(F_i)`. No cached token in the numerator. May include early generation. With few new tokens this mostly reflects fixed costs. |
| Individual decode | `(G_i − 1) / (E_i − F_i)`, then mean across readers. |
| Aggregate decode | `sum(G_i − 1) / (W − min(F_i))`. Includes delays between readers, pending prefill and idle gaps. |
| End-to-end output rate | `sum(G_i) / W`. Includes all input waiting. |
| Stream overlap | Intersection of intervals from each first event to completion. Worker messages and client SSE measured separately. Neither establishes GPU batch shape. |
| Visible and reasoning length | Original token positions delimited by the pinned vendor parser. Control tokens, other recipients and forced output after the first end-of-turn are separate. |

A forced 256-ID completion can include invisible work after end-of-turn. A generated ID is a unit of computation, not a character. The separate natural-stop workload reports the number of stops, first answer, completion, reasoning, visible length, both required phrases and final question mark. Those last checks say little about literary quality.

The primary unit of repetition is a group. Timing and rate tables report medians and observed minima and maxima of group statistics. There are also linearly interpolated 25th and 75th percentiles in the CSVs (type 7). The group-average answer statistic has a variable denominator. Check the answer counts and the number of groups with any body. A paired wall ratio divides the baseline time by the comparison time **within the same set**, then takes the median of the ratios. With few trials, ranges are descriptive. No tail probability or significance estimate is implied.

## Memory and stopping rules

The monitor samples macOS `proc_pid_rusage` physical footprint and RSS separately for the Python server and native worker. It sums the two processes for each measure. The reported peak is the largest sample in the timed interval. It includes retained memory and can miss short spikes. It excludes the load before the worker is ready. Physical footprint is neither total device allocation nor KV size. RSS is separate and should never be added to footprint.

The [guard](../bench/pressure.py) requires normal pressure and at least 10 GiB of free disk. It treats free plus file-backed pages as a reserve indicator. It caps the larger of footprint and RSS at the lesser of the initial indicator minus 28 GiB and 132 GiB (140 GiB for official 512K). The latter case requires at least 164 GiB of starting reserve. It stops on non-normal pressure, reserve below 28 GiB, swap use or swap-out growth over 32 MiB, or compressor growth over 6 GiB. Process samples run at roughly 0.2 s, speeding up to roughly 0.1 s above 85 GiB. VM page statistics are updated every second at lower usage. Only the benchmark process group receives shutdown signals.

In the earlier comparison two attempts at eight official 512K readers after a 256-output owner were stopped by the monitor. The first measured 132.86 GiB. The second reached 134.27 GiB with a compressor increase exceeding 6 GiB. No incomplete group is assigned an elapsed time or included in the speedups. The [old measurements](data/history/README.md) identify the completed single-reader intervals and the subsequent one-token owner. Failure on a busier system can occur even at the same nominal RAM size.

## Run the workload

Use the [build environment](build.md), the verified model and both variants. Run one benchmark worker at a time. Keep raw logs outside tracked files. Use a new path for each campaign. The full run is long, about nine hours on the tested system. The short commands below are independent alternatives.

```sh
# A small first comparison
python benchmark.py --out .local/runs/quick official:8:shared:0 exact:8:shared:0 turbo:8:shared:0
python summarize.py collect --runs .local/runs/quick --data .local/quick-data
python summarize.py render --data .local/quick-data --out .local/quick-results

# All five sets of the main 512K comparison
python benchmark.py --out .local/runs/shared --set warm512
python summarize.py collect --runs .local/runs/shared --data .local/long-data
python summarize.py render --data .local/long-data --out .local/long-results

# Full campaign, including 512K private documents
python benchmark.py --out .local/runs/all --set all
python summarize.py collect --runs .local/runs/all --data .local/export
python summarize.py render --data .local/export --out .local/results --full
```

Use `--models /path/to/parent` for an existing model directory. `--work` is the same build root used by `glimmer.py`. For smaller sets omit `--full` when rendering. Use new directories for the CSV export and rendered report. Open `README.md` there to see the available tables and figures. The full report also generates `compare.html` and both README charts for [eight readers](results/overview.svg) and [one reader](results/throughput.svg).

A completed case can be skipped via `--resume` after checking the same requests, worker, cache counts and process shutdown. Preserve any failed folder for diagnosis, confirm shutdown and adequate memory, then move the failed folder outside the run root before retrying. There is no automatic retry. Avoid concurrent launches from different work directories.

To regenerate the performance figures and tables from the included rc6 records, run this command from `metal/` using Python 3.12. No model, Python packages, network or GPU are needed for this step.

```sh
python3.12 -B summarize.py render --data docs/data/measured --out .local/recomputed --full
diff -ru docs/results .local/recomputed
```
