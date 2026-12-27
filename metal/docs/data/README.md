# Data guide

The [performance report](../performance.md) and charts use the **rc6** records under `measured/`. The [rc7 checks](../rc7.md) use separate [worker hashes](rc7/workers.csv), [response digests](rc7/low-requests.csv) and [score comparisons](rc7/scores.csv).

[Method](../protocol.md) · [Rendered tables and charts](../results/README.md) · [Historical controls](history/README.md)

The three inputs under `measured/` are sufficient to reconstruct the public statistics and charts. CSVs contain identifiers for synthetic tests, UTC timestamps, times relative to the group start, SHA-256 digests and counters. Raw prompts, generated text, reasoning text, sampled ID arrays, ports, PIDs, local paths and driver logs are not included. The fixture code generates the inputs again. All file and message hashes use SHA-256. The request body is a compact UTF-8 JSON object. The ID digest covers a compact JSON array of integers without spaces.

| Input | Row | Key facts |
|---|---|---|
| [launches.csv](measured/launches.csv) | One worker process group | Normal executable and library hashes, limits and measured memory, model startup, setup and stop timestamps. `capture` is the requested override. Zero means automatic. |
| [windows.csv](measured/windows.csv) | One gate release | `run` and `group` index the measurement. `wall_s` includes the final SSE close. Physical footprint and RSS are separate peaks. |
| [requests.csv](measured/requests.csv) | One user | Prompt, cache and output lengths, seed, sampling, hashes, answer timing and finish. Join on `run`, `group`, `index`. |

`phase` identifies the cache state. `named` marks distinct session IDs. `label` distinguishes individual role-play scenes. `trial` is zero based. `k` is nominal context in 1,024-position units. The four natural scenes use the actual input length in `prompt`. `strength` is the numeric value in the rendered prompt. `harness_sha` hashes the sorted relative-path and digest pairs for the harness files recorded at launch. See [data quality](../protocol.md#data-quality) for exclusions.

`worker_submitted_s` and `worker_done_s` are callback times, not timestamps from the GPU. `prefill_ms` and `decode_ms` are worker reports and are not used as throughput denominators. `ttft_s`, `body_s` and `done_s` are elapsed from the common gate. Subtract `start_s` to measure from an individual POST. `observe_us` covers request metadata collection in the submit callback, only part of the observer cost.

`reason_tokens`, `answer_tokens`, `other_tokens`, `frame_tokens` and `after_eot` sum to the worker output length. `answer_match` and `reason_match` compare parser reconstruction with the stream digests. The separate one-token registration is only a setup charge and can end in a partial control header. No answer is scored for it. `partial_header` is the number of trailing IDs within `frame_tokens` that start a new message after an end-of-message marker but never reach the message body. These IDs still count toward throughput. Empty timing fields mean unavailable or unreached. No timeout value is imputed. `words` and `question` apply to role play only. The additional `quoted_question` diagnostic records a final full-width question mark followed only by one or more closing marks (」, 』, ” or ）). This is a failure of the original literal final-character check.

## Derived files

| Output | Interpretation |
|---|---|
| [individual.csv](../results/individual.csv) | One row per request plus individual decode speed |
| [waves.csv](../results/waves.csv) | One elapsed window, concurrent clients and streams, prompt and output totals, body counts, all time and rate definitions |
| [summary.csv](../results/summary.csv) | Group medians, ranges and quartiles, nonempty observations per metric, total observations and task checks |
| [charges.csv](../results/charges.csv), [summary](../results/charge_summary.csv) | Registration added per matched trial. `with_256_s` omits retries. Missing private trials stay empty. |
| [pairs.csv](../results/pairs.csv), [ratios](../results/ratios.csv) | Matched variants on identical request bytes, rendered prompts and seeds. Time and footprint use reference divided by variant. Rates reverse that division. Body ratio requires all readers in both groups. |
| [builds.json](builds.json), [regression results](frozen.csv) | Build hashes and output regression checks. The checks do not contribute to timings. |

All ratios have an explicit denominator. In particular, `independent_over_owner` in the charges file compares two cache workloads of the **same runtime**. It never measures a gain over another runtime.

## Provenance and agreement

[Benchmark builds](builds.json) · [Validation builds](review-builds.json) · [Client source hashes](harness.json) · [Compatibility records](compatibility/README.md). Only timed runs contribute to the speed tables.
