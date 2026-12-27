# Meta rc6 compatibility data

[Interpretation and replay commands](../../compatibility.md) · [Computed panel totals](summary.csv) · [Historical timings](../history/README.md) · [rc6 benchmark data](../README.md) · [rc7 checks](../../rc7.md)

These are comparison records. They are separate from the speed tables. A request, an output ID, a row of 202,048 scores and an individual scalar are different units.

## Which files answer which question?

| File | Unit and use |
|---|---|
| [legacy.csv](legacy.csv) | One xhigh request per row, ordered by trial and wave. Includes the slot cap, actual wave size, task, seed, sampling, cache, output limit, evidence counts and request, ID and score digests. [Historical worker identities](legacy-builds.json). |
| [regress.csv](regress.csv) | Normal Meta rc6 and Exact at the **same** cap, either 1 or 8. At cap 8 the context ceilings differ. |
| [measured-differences.csv](measured-differences.csv) | Direct comparison of the 343 paired ID sequences per variant from the timed campaign. `prefix_ids` is the length of the common **generated** prefix, including structural tokens. This is separate from input cache reuse. |
| [replay.csv](replay.csv) | Normal workers at cap 1. The archive key is `section, label` within each engine. The last two tool calls have identical payloads, including seed. Use labels to keep them separate. |
| [ordinary.csv](ordinary.csv) | Normal free generation in the paired score tests. Key `suite, run, seed`. The anchor in each suite is `rc1`. A row for that worker is its own control and is excluded from the summary. |
| [fixed.csv](fixed.csv) | The corresponding test builds on the official free history. Key `suite, run, seed`. Remove `-trace` from `run` to find the same execution policy in the ordinary table. The reference is always `ref-trace`. |
| [calls.csv](calls.csv) | Input slices in the three scheduler controls. `rows` counts decoder input positions, including interleaved generation. `offset` locates the slice. For the last slice, `score_rows` and `row` identify the logits shape and row of the **first changed target score**, if any. This may be a later call. |
| [order.csv](order.csv) | Absolute rank within each worker by the observed time of submission to the native worker client. Includes the two leading single-reader requests in the 8K control. It does not measure execution order inside Metal. `ordinary8` is the ordinary eight-slot regression. The remaining names omit the `-8` suffix in the main records. |
| [workers.csv](workers.csv) | Worker and Metal library SHA-256, actual caps, context, DFlash flag, template strength, counts and shutdown status for each verification process. [Observer recipes](observers.json) record the test build inputs. `decodes` is the scheduler limit, separate from the draft length. `capture=0` in a native command selects the default transient count where applicable. |
| [summary.csv](summary.csv) | Control pairs recalculated by [verify_compatibility.py](../../../verify_compatibility.py), including both low-effort datasets. Missing columns mean the check was not made. Never sum across panels to count unique requests. |

`exact` and `turbo` identify the variants in each dataset. Use the [worker hashes](workers.csv), [benchmark build records](../review-builds.json) and [archived hashes](legacy-builds.json) to distinguish builds. `test-reference` and `test-exact` are score observers. `restore-…` denotes a replay. `rc8-d1` and `rc8-d8` set one and eight decode reservations respectively on an eight-slot rc6 server.

## Positions, digests and missing cells

- `request_sha` covers the serialized HTTP body including the template date and seed. `prompt_sha` covers the rendered prompt. `id_sha` hashes the compact JSON array of the generated integer IDs. The historical single-reader file calls the body digest `req`. In the historical eight-slot set, some runs use different session names for otherwise identical rendered inputs. See `identical_request_bodies`.
- `reason_equal`, `body_equal` and `tools_equal` refer to digests of the response fields. The replay compares ordered tool deltas after dropping transport-generated call IDs. `finish` is compared separately. `call_correct` checks the expected function and typed arguments. `call_only` asks whether there were zero visible text characters.
- Offsets of differences are **zero-based generated positions**. An empty first-difference cell means all compared entries matched. `score_mismatch` and `draw_mismatch` list offsets and inclusive ranges. The absolute key is seed and prompt length plus offset. A forced row counts once, after computing the unforced draw. Rejected speculative rows are excluded.
- `fp32_ref_sha` and `fp32_sha` hash all raw FP32 bytes for that request in logical order. `ref_chain` and `chain` are SHA-256 over the concatenated **binary** SHA-256 digests of individual rows, matching the older `score_digest_chain` convention. The raw score comparisons happened before the temporary tensors were removed. Rehashing a summary cannot replace a new byte comparison.
- `chunks` and `ref_chunks` list observed prompt blocks after reuse. `16x511 16` means sixteen 511-token blocks followed by one 16-token block. `same_chunks` compares offsets, lengths and per-block input ID digests. `input_blocks_sha` hashes the compact JSON list of these triples on the comparison worker.
- `model_rows` lists distinct row counts at committed target draws. `multi_owner_rows` counts positions in calls with more than eight rows in this seven-proposal implementation. It does not infer the number of simultaneous requests from the slot cap. Legacy `packed` is the historical joined-draw count.
- The worker flag `dflash=7` is the initial CLI option. Turbo can choose a different verification policy internally. No Turbo FP32 equivalence is claimed.

The [input generator](../../../bench/archive.py) checks each synthetic request against its recorded hash.
