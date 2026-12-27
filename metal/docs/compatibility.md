# Exact compatibility with Meta rc6

[Current rc7 results](rc7.md) · [Reproduce the checks](recheck.md) · [Data guide](data/compatibility/README.md) · [Totals](data/compatibility/summary.csv)

**Use one active slot on the official server.** On M5 Ultra, Exact matched all 23 low-effort requests with that setting. A separate test using eight official slots matched none of 78 sequences. The sections below explain the different comparison conditions.

The reference is Meta’s unmodified `muse-inference==0.1.0rc6` Mac package. Match the model, rendered prompt, template date, seed, sampling parameters and ordered cache history. Exact can process requests concurrently while the reference handles them in sequence.

## Normal binaries and test binaries

| What we checked | Reference | Candidate | Evidence |
|---|---|---|---|
| Free generation | Installed rc6 worker | Exact | Integer output arrays, including structural tokens. Also prompt hashes, cache counters, reasoning and body digests, ordered tool deltas without random call IDs, and termination. |
| Fixed-history numerics | `test-reference` from the pinned upstream source | `test-exact` on the Exact layer | FP32 bytes for **all 202,048 vocabulary entries** and target draw before enforcing the history, at each committed position. |
| Build regression | Recorded outputs for each variant | Exact and Turbo | [25 responses per variant](data/frozen.csv), including 128K and eight readers. |

[Ordinary worker hashes](data/review-builds.json) · [Observer input hashes](data/compatibility/observers.json) · [Worker launch matrix](data/compatibility/workers.csv) · [Original rc6 and historical hashes](data/compatibility/legacy-builds.json)

The ordinary workers report token IDs directly. For score checks, both observers replay the official response. They compare the sampled ID and raw bytes of every finite score row at the same seed and position **before** forcing the next token. The reference observer must also match the ordinary worker’s draw. Only committed positions count. Neither observer contributes performance measurements.

## Low effort, single-slot control

Exact matched [23/23 responses](data/history/solo.csv) and all 5,230 IDs in the [replay](data/compatibility/replay.csv). The other output fields, finish reasons and cache counts agreed. Turbo reproduced its own 23 responses and matched zero complete rc6 sequences.

Each section used a fresh process with one active and one saved slot, a 1,048,576-position limit, temperature 1, top_p 0.95, top_k 64, template strength 8 and date `2026-12-22`.

| Section | Requests | Reference IDs | Seed and cache history |
|---|---:|---:|---|
| Japanese story | 5 | 992 | 31,920,070 plus 0, 103, 206, 207, 208. First 8,192 cold, then 8,191 hits. |
| English story | 5 | 992 | Same offsets from 31,921,073. Same lengths. |
| Four Japanese role-play scenes | 4 | 2,027 | 889216, 892439, 895662, 898885. Each has its own system message. Natural stop. |
| Corrected warehouse and inventory tool | 9 | 1,219 | 84670–84673 and 85019–85022, then 85022 again. Shared background, then an exact repeat. |

Function and typed arguments were correct in 9/9 cases for all three. Responses without extra prose were 8/9, 8/9 and 6/9 for rc6, Exact and Turbo. No tools ran. In the last two requests, the same body and seed at rc6 gave 66,326 and 66,386 cached positions. The former included prose and the latter did not. That is why matching only the most recent message and seed is insufficient.

The [ordinary short regression](data/compatibility/regress.csv) adds a code request, a natural response, edits and a 128K pair. At cap 1 it gives **7/7, 1,303 IDs**. The first 128K request reused 149 positions from the preceding conversation. These panels share some requests. Their denominators must not be added.

## Why the eight-slot comparison differs

The [single-trial eight-slot comparison](data/history/requests.csv) found **0/78** complete 256-ID matches. Each of 8K, 64K and 512K contributed one initial read, one repeat, eight shared questions, eight independent reads and eight individual replays. Even the first two run under an eight-slot launch. The rendered prompt hashes, seeds and reuse counts align. HTTP body hashes align for 54 pairs. The 24 multi-reader 512K cases used named sessions on Meta and anonymous requests on Exact and Turbo. Their registration histories also differed.

The [repeated timing runs](data/compatibility/measured-differences.csv) align both HTTP payload and rendered prompt for all 343 matched comparisons per variant. The same scheduler caveat persists. The official 512K prefix and context limits still differ from the custom builds. See the [precise launch exceptions](protocol.md#settings-that-differ).

| Repeated eight-slot comparison with rc6 | Exact equal sequences | Turbo equal sequences |
|---|---:|---:|
| 8K, fixed 256 | 0/130 | 0/130 |
| 64K, fixed 256 | 0/130 | 0/130 |
| 512K, fixed 256 | 0/66 | 0/66 |
| Natural Japanese role play | 0/12 | 0/12 |
| One-token 512K registration, kept separate | 5/5 | 5/5 |

Of the 326 fixed pairs, 30 had only one active client. None matched in full. This does **not** mean every ID changed. The common generated prefix, including markers, had median length 11 (range 3–94) for Exact and 8 (3–61) for Turbo. The 40 additional anonymous questions per custom worker have no comparable ordinary stock eight-slot run. We exclude them from this table.

### A controlled scheduler change

The [pinned executor](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/runtime/mlx_executor.cpp#L472-L474) gets its preferred width from the export. We observed 512. The [stock scheduler construction](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/runtime/runners/batching_bootstrap.cpp#L368-L375) reserves `d = max_decode_sequences` rows. Its per-prompt maximum here is `512 - d`. The normal launcher sets `d` from the concurrency cap. That gives 511 for one slot and 504 for eight, even when only one client is active. The [Exact bootstrap](../optimizations/glimmer/exact/native.patch) and [scheduler](../optimizations/glimmer/exact/files/ox_scheduler.h) retain a width-minus-one cap per owner.

We set the native session and inflight limits to eight, held the context at 327,680 and changed **only** `--max_decode_sequences` between 8 and 1 in a [control launcher](../bench/slot_control.py). The driver verifies equal native executable and Metal library hashes and compares native command arguments after removing this one flag. A standard unmodified eight-slot CLI run cross-checks the launcher. This flag concerns the scheduler, not DFlash's proposal count.

With prefix storage disabled, ten separate prompts used seed `974120 + input length` and a fixed 128 outputs each. The explicit eight-decode run reproduced the normal eight-slot CLI in 10/10 requests. Versus rc6 at one slot, 8/10 sequences, 1,024/1,280 score rows and 1,260/1,280 draws agreed. With one decode reservation all ten, all 1,280 rows and all draws agreed. Exact at eight slots also matched all of them.

![Observed split sizes, matching score rows and mismatching target draws](data/compatibility/blocks.svg)

The 513- and 8,192-position prompts showed a score difference at the **first** predicted position. Their first changed draws occurred at zero-based offsets 24 and 47. These were also the first differing IDs in free generation. Six other prompts had different block boundaries and identical rows. There is no universal cutoff at 504 or 512.

### The same split can still give different results

We repeated the 8K first read, replay and eight follow-up questions, holding eight saved prefixes and the context ceiling fixed for all workers. We changed whether the eight follow-ups were issued serially or together, and repeated the scheduler control. The first two requests in each panel were always serial.

| 8K requests, cap 8 | Decode limit | Equal ID sequences | Equal score rows | Equal draws |
|---|---:|---:|---:|---:|
| Questions one at a time (rc6) | 8 | 0/10 | 0/2,560 | 2,288/2,560 |
| Questions one at a time (rc6) | 1 | 10/10 | 2,560/2,560 | 2,560/2,560 |
| Questions one at a time (Exact) | 8 | 10/10 | 2,560/2,560 | 2,560/2,560 |
| Questions together (rc6) | 8 | 0/10 | 0/2,560 | 2,290/2,560 |
| Questions together (rc6) | 1 | 2/10 | 527/2,560 | 2,334/2,560 |
| Questions together (Exact) | 8 | 10/10 | 2,560/2,560 | 2,560/2,560 |

The eight-slot rc6 control with one decode reservation matched both serial setup requests. When all eight questions arrived together, the input block sequence still matched the single-slot run **for every request**. Yet each question had a different output. [Call-level evidence](data/compatibility/calls.csv) shows why it is unsafe to infer the physical batch from the decode reservation.

- With eight reservations, the 13 fresh input IDs per question occurred in decoder calls of 13 through 20 input positions. Earlier readers contributed additional generation positions. The owner and its replay already had different score rows from the one-slot reference.
- With one reservation, the first question used a 13-position prompt call. Each remaining question used a 14-position call, including one other generation position. The first reader's score changed at output offset 8 in a call with two selected logits rows. The other seven first changed at offset 1 in a 16-row verification, row 8. The reference had eight rows, row 0. The [stock implementation](https://github.com/pytorch/executorch/blob/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574/examples/models/muse-glimmer/runtime/mlx_executor.cpp#L1155-L1180) can feed multiple sampled owners into speculation after a mixed call.
- In the standard eight-slot rc6 comparison, the ordinary CLI and the explicit eight-decode launch agreed on all ten responses within this panel. But comparing the same ordinary command with the separate cap-eight regression gave **3/10** matching sequences, including the two serial requests. Worker-client [send order](data/compatibility/order.csv) differed. Timing or a particular order is not isolated as the sole cause. In the eight-decode control at seed 62008243, the first different ID versus rc6/1 was at offset 9 in the ordinary run and 11 in the observer run. That mismatch is retained. The eight-decode trace describes the observed run only.

**Changing the decode reservation alone did not restore single-slot output under concurrent load.** The tests link the setting to different prompt blocks and scores. They do not isolate a particular arithmetic operation, mask or cache update. The 78 single-trial requests and the scheduler controls are separate datasets.

## Low effort, fixed history and actual concurrency

The table compares **rc6/1 against Exact**. The ordinary and observed arms use the same requests. The 8K, 64K and 512K shared tests use anonymous sessions, a 256-output owner and a replay before the eight questions. The official worker receives those questions in order. The 512K test is different from the named, one-output registration used for the main speed comparison. Do not compare their wall times.

| Workload | Exact slots active / saved | Equal ID sequences | Equal FP32 rows | Equal draws | Draws in >8-row calls |
|---|---:|---:|---:|---:|---:|
| Mixed short | 1/1 | 5/5 | 1,047/1,047 | 1,047/1,047 | 0 |
| Storage off, C=1 | 8/0 | 10/10 | 1,280/1,280 | 1,280/1,280 | 0 |
| Independent 8K × 8 | 8/0 | 8/8 | 2,048/2,048 | 2,048/2,048 | 1,997 |
| Shared 8K | 8/8 | 10/10 | 2,560/2,560 | 2,560/2,560 | 1,990 |
| Shared 64K | 8/8 | 10/10 | 2,560/2,560 | 2,560/2,560 | 1,969 |
| Shared 512K | 8/8 | 10/10 | 2,560/2,560 | 2,560/2,560 | 1,958 |
| 8K slot control | 8/8 | 10/10 | 2,560/2,560 | 2,560/2,560 | 1,990 |
| 8K control, serial | 8/8 | 10/10 | 2,560/2,560 | 2,560/2,560 | 0 |

These checks cover 73 comparisons and 17,175 positions across 50 distinct request bodies. Some inputs recur in multiple tests. The slot control uses 327,680 positions and eight saved prefixes on both sides. The main shared 8K run uses a 1,048,576-position ceiling and one saved prefix at rc6. In all cases the reference uses one active slot.

The [request table](data/compatibility/ordinary.csv) has exact seeds, prompts, cache counts and first differences. [Fixed rows](data/compatibility/fixed.csv) include measured input splits and target shapes. With storage off, the independent eight each consumed 8,192 fresh positions. Shared questions reused all but 13 input positions. For example, the 8K shared wave used joined calls for 1,990 of its 2,048 target draws. Calls covered 1, 8 and multiples of 8 up to 64 rows. This is observed execution, independent of nominal concurrency.

## Historical xhigh coverage

Across 25 trials, Exact matched the official worker on **306/306 sequences**. The two observers matched on all **71,551 score rows and draws**. The replay reproduced the archived ID and score digests. These are the same requests, counted once.

The number of draws in calls with more than eight rows changed from 16,697 to 16,707 across runs. All checked scores and draws still matched. Compare `packed` in [the archive](data/compatibility/legacy.csv) with `multi_owner_rows` in [the replay](data/compatibility/fixed.csv) by trial and seed.

| Workload | Requests | Generated IDs and committed rows |
|---|---:|---:|
| 8K Japanese and English, 32K, 128K, 256K, 512K and near 1M, including replay, append and edit | 42 | 7,136 |
| Extra 8K seeds | 12 | 2,816 |
| Role play, quote, retrieval, code, JSON and tool tasks | 16 | 21,828 |
| Repeat group with three enlarged limits | 4 | 17,110 |
| Sampling parameter sweep | 16 | 1,024 |
| Verification boundaries | 3 | 409 |
| Edits and cache boundaries | 11 | 504 |
| Shared 8K | 87 | 8,122 |
| Independent 8K | 28 | 4,480 |
| Shared 128K | 87 | 8,122 |

[Per-request manifest and seeds](data/compatibility/legacy.csv) · [Reproducible inputs](../bench/archive.py) · [Trial replay commands](recheck.md#4-replay-the-historical-xhigh-panels)

- The reference was always serial. Exact slot caps 1, 4, 8 and 16 account for 104, 30, 58 and 114 requests. The parallel suites include six serial owner registrations. Actual multi-client waves total 196 requests. Each worker kept one saved prefix. 251 requests reused at least one position.
- The near-limit series includes 1,048,320 input plus 256 output positions, and a later 1,048,512 plus 64. Shorter cases do not imply coverage of every boundary. The archived wave index is per trial. Starting a later request on a new server changes the experiment.
- The date is `2026-12-22`, reasoning effort xhigh. Of the 306 requests, 292 used temperature 1, top_p 0.95, top_k 64. Fourteen controls varied temperature, top_k or top_p. There are 305 distinct serialized bodies. Rebuilding an earlier prefix repeated one 2,272-ID response. The rows include shared histories and are not independent samples. Three deliberately altered histories are excluded.

## Turbo and remaining limits

Turbo keeps the model's INT4 weights. It retains BF16 backing storage while using additional INT8 representations on eligible shared history, changes attention math, and can rearrange sampling intervals to couple the target draw to a proposal. A shared seed will then pick different IDs even for some similar score rows. In [earlier observer data](data/history/README.md#turbo-numerics) no entire score row matched out of 3,086 positions. Agreement of the highest-scoring token was 92.97%, and the mean effective total variation distance was 0.06244. Those figures describe that fixed history, not task accuracy. We do not extend the Exact claim to Turbo.

This evidence covers text on one M5 Ultra, the pinned model, Python package, compiler and explicit settings. It does not cover images, every possible input, all decoding policies, arbitrary arrival or cancellation orders, long-term operation, different machines or future kernels. A build hash or a matching text string alone cannot certify full numerical equivalence.
