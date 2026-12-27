# Historical controls

These single trials use Meta rc6, Exact and Turbo. They are excluded from the [repeated benchmark](../../performance.md) and its speedup ratios. [Build comparison](../frozen.csv)

## One-slot runs

[solo.csv](solo.csv) contains 23 low-effort requests per runtime across Japanese, English, four role-play scenes and tool generation. Both active and saved slots were set to one, with a 1,048,576-position limit. Timings came from ordinary runs. ID digests came from separate observed replays of the same requests. A 64K tool conversation has a different task and input length from the present 65,536-position dialogue.

| 8K Japanese cold read, one trial | New input/s | TTFT s | Decode/s | Done s |
|---|---:|---:|---:|---:|
| Meta rc6 | 2,249 | 3.642 | 57.4 | 8.084 |
| Exact | 3,179 | 2.577 | 87.7 | 5.485 |
| Turbo | 3,434 | 2.385 | 106.1 | 4.788 |

## Eight-slot runs

[requests.csv](requests.csv) and [waves.csv](waves.csv) retain 234 fixed-length requests grouped into 45 completed windows across 8K, 64K and 512K. These measurements were cross-checked against both the raw HTTP records and worker summaries. The 512K stock [registration](registration.csv) was a separate one-output setup. For the two custom builds, an anonymous 256-output owner was followed by a replay and the eight anonymous questions. The [repeated 512K benchmark](../../performance.md) uses one registration token and named readers for all three runtimes.

| 512K, seconds, one observation | Cold C=1 | Warm shared C=8 | Cold + shared | Independent C=8 | Personal replay C=8 | Independent / (cold + shared) |
|---|---:|---:|---:|---:|---:|---:|
| Meta rc6 | 597.03 | 48.36 | 645.39 | 4,825.21 | 38.00 | 7.48× |
| Exact | 412.06 | 35.49 | 447.55 | 3,384.63 | 38.81 | 7.56× |
| Turbo | 294.58 | 10.83 | 305.40 | 2,446.51 | 15.74 | 8.01× |

The last column compares **the same engine** on two different input patterns. All three benefit from reading one document instead of eight. For Meta the sum uses the separate 256-output cold read. Its actual registration plus shared cost was 592.05 + 48.36 = 640.41 seconds. Exact and Turbo used anonymous sessions for independent requests too.

### Safety record

[Startup probes](probes.csv) capture the rc6 size check. In the first [stopped attempt](interrupted.csv) the process footprint reached 132.86 GiB. The second reached 134.27 GiB and the compressor rose from 5.45 to 11.98 GiB. Both stopped while processing the group. `observed_s` for an incomplete group is time until interruption only. Eight first events arrived but there is no makespan or throughput estimate. The first completed cold read and replay are retained once. The repeated measurements on the second attempt and both incomplete shared groups were excluded. The successful long stock run then used a fresh one-output registration as described in the [protocol](../../protocol.md).

## Turbo numerics

The [fixed-history test](turbo-numerics.csv) compared instrumented builds of Exact and Turbo on 3,086 positions. Each step used the same next token in both builds. Tasks included Japanese, English, editing, code, structured output and short reasoning. The test sampled 428, 428, 709, 733, 396 and 392 positions at 8K, 64K, 128K, 256K, 512K and near 1M respectively. Settings were xhigh, temperature 1, top_p 0.95 and top_k 64.

| Matched positions | Count out of 3,086 | Fraction |
|---|---:|---:|
| All FP32 scores identical | 0 | 0% |
| Same highest-scoring ID | 2,869 | 92.97% |
| Same sampled ID in the two policies | 1,975 | 64.00% |
| Same ID when replaying both score rows with the earlier logical-position random number | 2,676 | 86.71% |

The average overlap of the 64 highest-scoring IDs was 87.95%. Mean full-vocabulary KL in the Exact-to-Turbo direction was 0.02972 nats. Mean total variation after sampling filters was 0.06244, computed from the native 32-bit draw intervals. The Turbo proposal policy can rearrange these intervals to improve agreement with a draft while preserving the mass assigned to each token for **its own** score row. Different score rows still give different probabilities. Replacing that policy with the earlier random-number mapping changed the selected Turbo ID in 1,104 positions, holding the Turbo scores fixed. These paired observations do not establish unbiased sampling or equal task quality.

Use `python -S verify_compatibility.py` to recompute the figures. Each row identifies a size, synthetic task, seed and absolute position. Columns include FP32 equality, logit RMS and maximum absolute difference, KL, argmax equality, top-64 intersection divided by 64, effective total variation, sampled ID equality, simulated logical-position equality and agreement of the two draws within Turbo. Model outputs and per-token probability vectors are excluded.
