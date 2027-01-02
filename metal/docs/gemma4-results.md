# Gemma 4 31B measurements on M5 Ultra

[Setup](gemma4.md) · [日本語](gemma4-ja.md) · [Server comparison](gemma4-servers.md) · [Reproduce](gemma4-checks.md) · [API](gemma4-api.md) · [Implementation](gemma4-runtime.md)

Use **Standard** for a first run. For English and code, try `--draft full` on Standard. For Japanese dialogue, compare Turbo on the same target with the teacher identified below. Across 60 Japanese replies per profile on oQ4e at 32K, Turbo generated 6.8% more IDs per second. Mean elapsed time for the first two replies fell by 0.30 seconds. The anonymous reading raised more concerns with Turbo.

[![Six Japanese roles on oQ4e at 32K. Standard and Turbo decoded at 89.95 and 96.06 tok/s. The first two replies including prefill took 13.71 and 13.41 seconds on average.](gemma4-data/profiles.svg)](#six-japanese-roles-on-oq4e)

## What was measured

See the [streaming HTTP benchmark](gemma4-servers.md) for two comparisons, one using the same weights and one choosing each runtime’s fastest tested configuration. It measures what reaches the client. The charts on this page use timings inside the runtime and count generated IDs.

- One 80-core M5 Ultra with 256 GiB, macOS 27.0, Xcode 27.3 and arm64 Python 3.12.14. One GPU worker, one active conversation. Each timing process loads a model, warms up on a short sum, then starts fresh conversations. The public application benchmark includes template rendering, incremental decoding and prompt retention. HTTP has its own table.
- **IT** is the locked standard 4-bit target. **oQ4e** is a separate mixed-bit derivative. See [scope and terms](distribution.md#gemma-models-and-tools). No further target compression. The teacher in parentheses calibrated the **Assistant**. An IT user can build Turbo entirely with IT. Turbo (oQ4e) on IT uses the other teacher and requires a separately authorized checkpoint.
- Temperatures, nucleus and candidate limits for natural generation were 0.8, 0.95 and 0 respectively. Thinking was disabled. The limit was 2,048 output IDs per request. Each profile follows its own actual replies. A fixed seed is not a guarantee of the same text across profiles. The sample is too small for a general quality ranking.
- **Prefill** is the initial prompt ID total divided by the time to build the first checkpoint, in tok/s. First ID and first nonblank text times include rendering. Two replies include the initial prompt, the first answer, a new user message and the answer to that message. Times exclude model load and warm-up. The MLX peak is an allocation counter during the measured turns. It does not measure total physical memory.
- **¹ Decode** counts committed IDs after the first in each reply, including any terminal ID in that interval. Rates use the sum of those counts divided by their corresponding total decode seconds. IDs and milliseconds per call use the number of target verification calls. They include the effects of proposal, verification, sampling, KV update and delivery during decode. Different answers can have different lengths and different acceptance rates.

## Two Japanese roles

[![Japanese chat on IT and oQ4e. At 32K on IT, prefill rose from 2,855 to 2,893 tok/s and decode from 92.84 to 97.40 tok/s with Turbo.](gemma4-data/throughput.svg)](gemma4-data/timings.csv)

The chart uses the Japanese draft and all turns. Each Turbo run shown uses the same model for calibration and inference. The table also includes the other teacher on IT and the optional full draft.

Each [synthetic role](../checks/gemma4/examples.py) has five turns. The free subset uses turns 0, 1 and 3. Turn 2 changes an earlier fact and turn 4 asks about that change and an unresolved detail. The initial prompt includes the template and stays within 80 IDs of the nominal length. Next text is the median time to the first visible text on a later turn. First ID and two replies are means over conversations.

| Target | Profile (teacher) | Prefill | First ID, s | Next text, ms | Two replies, s | Free tok/s | All tok/s | MLX GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| oQ4e 16K | Standard | 3059 | 5.36 | 85 | 7.40 | 90.96 | 94.85 | 39.2 |
| oQ4e 32K | Standard | 2814 | 11.65 | 96 | 13.63 | 89.66 | 91.80 | 39.7 |
| oQ4e 16K | Turbo (oQ4e) | 3115 | 5.26 | 77 | 7.13 | 93.61 | 98.01 | 39.6 |
| oQ4e 32K | Turbo (oQ4e) | 2854 | 11.49 | 86 | 13.16 | 93.90 | 97.07 | 40.3 |
| IT 32K | Standard | 2855 | 11.48 | 94 | 13.51 | 90.45 | 92.84 | 31.4 |
| IT 32K | Turbo (oQ4e) | 2893 | 11.33 | 86 | 13.33 | 96.38 | 97.98 | 32.1 |
| IT 32K | Turbo (IT) | 2893 | 11.33 | 84 | 13.07 | 96.20 | 97.40 | 32.1 |
| IT 32K | Standard full | 2851 | 11.50 | 92 | 13.45 | 88.62 | 90.34 | 31.5 |
| oQ4e 32K | Standard full | 2816 | 11.65 | 106 | 13.91 | 83.22 | 87.31 | 39.8 |

Each configuration has two timed passes over the same cases with the same seeds (20 replies per length). The Standard full Japanese runs have one pass (10 replies per target at 32K). The single-pass rows are checks of an optional draft. Repeating a prompt and seed does not provide an independent example. For the Japanese draft on each target we reversed the order of Standard and Turbo (oQ4e) on the second pass. The IT-only calibration ran separately. The two profiles differ in proposal and projection choices, so differences in generation length can affect the time for two replies.

## Six Japanese roles on oQ4e

This larger check uses two seed offsets per role at 32K and reverses the order of the profiles for the second offset. It adds four roles to the two above. The sets overlap. Each conversation includes its own prior answers. All turns count, even if the response breaks a rule.

| Profile | Subset | Replies | IDs¹ | Seconds¹ | tok/s | IDs per call | ms per call | Characters |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | All | 60 | 4863 | 54.06 | 89.95 | 2.439 | 27.11 | 8042 |
| Standard | Free | 36 | 2990 | 35.03 | 85.36 | 2.307 | 27.03 | 4951 |
| Turbo (oQ4e) | All | 60 | 4890 | 50.91 | 96.06 | 2.542 | 26.46 | 8096 |
| Turbo (oQ4e) | Free | 36 | 2978 | 32.45 | 91.79 | 2.421 | 26.38 | 4912 |

| Profile | Prefill | First text, s | Two replies, s | p90, s | Later text, ms | p90, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 2815 | 11.65 | 13.71 | 14.03 | 95.8 | 108.6 |
| Turbo (oQ4e) | 2853 | 11.49 | 13.41 | 13.63 | 87.2 | 103.5 |

The first text and two-reply times are means for 12 conversations. Later text is the median across 48 follow-ups. Each p90 is the interpolated 90th percentile of that metric. Turbo had a higher decode rate on 49 of the 60 paired turns and a shorter wall time on 45. The sum of wall times fell from 199.93 to 194.57 seconds. Omitting one role at a time left the overall decode gain between 6.1% and 8.2%. On the 32 pairs whose longer answer was within 10% of the shorter answer by character count, the gain was 5.8%. This last comparison selects on observed length. Just 13 of the 60 pairs had the same input IDs after accounting for the prior turns.

### Reading the conversations

One AI reviewer read anonymized five-turn pairs with a separate randomized A/B assignment for each pair, without profile labels, speeds or lengths. This is a qualitative check with no independent human assessment. These are counts of replies out of 60 per profile.

| Profile | In range | Pronoun | Stopped | Voice | User lines | Assumptions | Memory | Instructions | Style | Repetition | Fluency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard | 50 | 58 | 60 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 1 |
| Turbo (oQ4e) | 52 | 56 | 60 | 0 | 1 | 1 | 2 | 2 | 0 | 1 | 3 |

- The first three columns after profile are successes. Range means 120–200 visible Unicode code points including punctuation and line breaks. Pronoun checks for the requested string, even if it appears outside a self-reference. Stopped counts a model stop token before the cap.
- The remaining columns count concerns. Voice covers character and register. User lines include actions attributed to the user. Assumptions cover unsupported claims about the user. Memory includes contradicting the initial facts, an update, a pending decision or a prior answer. Instructions cover missed questions. Style covers stage directions and text outside the requested dialogue. Repetition and fluency are reviewer judgments. A reply can have multiple concerns.
- At least one concern arose in 3 Standard replies and 9 Turbo replies. Standard invented an earlier line for the user. Turbo attributed its own suggestion to the user and, in another scene, treated a deferred decision as delegated. Among the four additional roles, the reviewer flagged 0 of 40 Standard and 4 of 40 Turbo replies. The counts come from only 12 conversation pairs, with repeated roles and correlated turns.
- Previous Japanese evaluations also found short replies, invented user actions and inconsistent recall of changed plans. One profile can look better on a speaking-style prompt and worse after a revision. Review your own conversations, especially when a long example precedes the request.

## English

A two-reply English writing exercise, repeated twice at identical seeds. Character counts and stops are pooled. This is one scenario. The Japanese shortlist affects which branches the verifier can try, while target sampling still evaluates the entire vocabulary.

| Target | Profile (teacher) | IDs¹ | Seconds¹ | tok/s | Characters | Stops |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| oQ4e | Standard | 852 | 8.37 | 101.74 | 3716 | 4/4 |
| oQ4e | Turbo (oQ4e) | 848 | 8.32 | 101.97 | 3734 | 4/4 |
| oQ4e | Standard full | 838 | 7.38 | 113.53 | 3590 | 4/4 |
| IT | Standard | 816 | 7.63 | 106.95 | 3654 | 4/4 |
| IT | Turbo (oQ4e) | 858 | 7.72 | 111.21 | 3618 | 4/4 |
| IT | Turbo (IT) | 846 | 8.17 | 103.56 | 3728 | 4/4 |
| IT | Standard full | 842 | 6.74 | 124.97 | 3698 | 4/4 |

The full draft gave the highest English decode rate on both targets here. The seven distinct first answers were 165–176 words against a request for 180, counting hyphenated words and contractions as single words. All seven follow-ups used a different memory and ended in a short question. A single prompt and seed cannot establish the best draft for other languages or tasks.

## Loopback HTTP

For all six roles across servers, see the [server comparison](gemma4-servers.md). This smaller test includes startup and replay.

Starting the process, checking files, loading the model and retrieving settings took 8.46–9.46 seconds across seven launches. We did not flush the OS file cache. To measure first-prompt latency separately, we kept the server running and used the first Japanese role once per configuration and length. Initial and later are seconds or milliseconds from the client call to the first nonblank SSE delta. The end columns measure through stream completion, including the corresponding request. Replay is the time to receive the second full JSON response again with the open prompt already cached. Generation still runs on replay.

| Target | Profile (teacher) | Initial, s | Later, ms | First end, s | Next end, s | New prompt IDs | Replay, s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| oQ4e 16K | Standard | 5.37 | 102.2 | 6.42 | 1.01 | 120 | 0.89 |
| oQ4e 32K | Standard | 11.64 | 102.1 | 12.60 | 1.06 | 103 | 0.94 |
| oQ4e 16K | Turbo (oQ4e) | 5.27 | 107.0 | 6.16 | 0.98 | 103 | 0.86 |
| oQ4e 32K | Turbo (oQ4e) | 11.46 | 103.8 | 12.39 | 1.05 | 101 | 0.93 |
| IT 32K | Turbo (IT) | 11.35 | 88.7 | 12.20 | 0.98 | 105 | 0.88 |
| IT 32K | Standard full | 11.48 | 94.3 | 12.50 | 1.05 | 111 | 0.95 |
| IT 32K | Standard | 11.48 | 92.8 | 12.46 | 1.13 | 112 | 1.04 |
| IT 32K | Turbo (oQ4e) | 11.34 | 87.9 | 12.35 | 1.16 | 112 | 1.05 |
| oQ4e 32K | Standard full | 11.63 | 101.8 | 12.63 | 1.14 | 101 | 1.02 |

The test sends the entire message list each time. New prompt IDs on the continuation include the previous answer rendered into history. Session reuse requires an exact prefix. The completion count, visible text digest, stop reason and prompt counts matched the application benchmark for all 18 streamed turns. The server accepts concurrent connections and queues requests. The backend processes one request at a time. The [HTTP check](gemma4-checks.md#live-http-and-cache-checks) also covers failed requests, disconnection, cancellation, retry and shutdown.

## Numerical checks

The optional baseline and same-shape development path each matched all 262,144 reference scores and draws on 308 positions per target, including prompts through 32K. These checks use [pinned MLX-LM](gemma4-checks.md#independent-numerical-reference). A separate [fingerprint test](gemma4-checks.md#synthetic-fingerprints) covers the selected builds, including rejected rows, sampled IDs and tree structure.

For served profiles, the reference reads the full prompt and advances one ID at a time along the tested history. `fixed` uses common labels. `live` follows each profile's own sampled tokens for at most 128 positions per case. The Japanese draft tests cover five short cases and four role prompts at 16K and 32K. Standard full covers only the five short cases here.

KL is the mean divergence from reference to tested full softmax in nats. TV uses the filtered distributions after the specified temperature, top-p and top-k. Top 1 is agreement on the best ID. ΔNLL is the mean tested minus reference loss on the selected label. Negative values on a self-generated path do not demonstrate better quality.

| Configuration | History | Rows | KL | TV | Top 1, % | ΔNLL | Max KL | >0.15 | Equal draws |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IT Standard full | fixed | 264 | 0.00379 | 0.0128 | 97.73 | -0.0084 | 0.542 | 1 | 253 |
| IT Standard full | live | 411 | 0.00111 | 0.0070 | 99.27 | -0.0025 | 0.034 | 0 | 403 |
| IT Turbo (IT) | fixed | 556 | 0.00430 | 0.0208 | 97.84 | -0.0165 | 0.326 | 1 | 520 |
| IT Turbo (IT) | live | 709 | 0.00295 | 0.0151 | 98.87 | -0.0017 | 0.261 | 1 | 686 |
| IT Standard | fixed | 556 | 0.00365 | 0.0201 | 98.20 | -0.0181 | 0.076 | 0 | 525 |
| IT Standard | live | 707 | 0.00358 | 0.0173 | 98.44 | -0.0020 | 0.250 | 1 | 680 |
| IT Turbo (oQ4e) | fixed | 556 | 0.00397 | 0.0207 | 97.84 | -0.0197 | 0.079 | 0 | 521 |
| IT Turbo (oQ4e) | live | 715 | 0.00301 | 0.0154 | 98.88 | -0.0038 | 0.261 | 1 | 687 |
| oQ4e Standard full | fixed | 264 | 0.00108 | 0.0091 | 99.24 | +0.0016 | 0.026 | 0 | 256 |
| oQ4e Standard full | live | 411 | 0.00177 | 0.0107 | 99.03 | +0.0008 | 0.058 | 0 | 397 |
| oQ4e Standard | fixed | 556 | 0.00320 | 0.0172 | 98.38 | +0.0071 | 0.065 | 0 | 532 |
| oQ4e Standard | live | 713 | 0.00294 | 0.0161 | 97.90 | -0.0016 | 0.064 | 0 | 679 |
| oQ4e Turbo (oQ4e) | fixed | 556 | 0.00340 | 0.0171 | 98.74 | +0.0053 | 0.058 | 0 | 528 |
| oQ4e Turbo (oQ4e) | live | 725 | 0.00303 | 0.0149 | 98.21 | -0.0034 | 0.115 | 0 | 690 |

The **Equal draws** column counts predictions where the same random number selects the same ID from both filtered distributions. It includes the unused draws on the fixed path. The screening thresholds are mean KL ≤0.01, mean filtered TV ≤0.03, top-1 agreement ≥97% and mean ΔNLL ≤+0.03. The count above 0.15 is for individual KL values. This screen does not establish output equivalence.

All complete rows met the mean screening thresholds. Five individual KL values exceeded 0.15, all on IT. Two were at answer offset 30 (zero-based) in the fixed Japanese market-stall continuation. Three were at offset 22 of the first 32K role on the sampled path. The draw changed at four of these five positions. Even a large divergence can leave the sampled ID unchanged. The 7,699 rows contain repeated cases and related histories.

Some subsets missed the thresholds. With the Japanese draft, the first prediction alone averaged 0.0420 filtered TV across nine oQ4e prompts. Across the nine IT prompts, the first fixed label had mean ΔNLL +0.1654. IT Standard agreed on top 1 at 96.96% of the 296 live Japanese role positions. These are small subsets. The differences can involve prompt computation, rounding, cache layout or verification shape. This test cannot isolate a single cause.

Neither Gemma profile offers Glimmer Exact's comparison contract. Follow-up answers can diverge quickly once a different ID has entered the history.

## Context and isolation

| Target | Profile (teacher) | Read, s | tok/s | Peak read, GiB | Target / draft end |
| --- | --- | ---: | ---: | ---: | ---: |
| oQ4e | Standard | 212.6 | 1233.1 | 53.18 | 262144 / 262144 |
| oQ4e | Turbo (oQ4e) | 211.6 | 1238.9 | 53.21 | 262144 / 262144 |
| IT | Standard | 211.2 | 1240.8 | 44.91 | 262144 / 262144 |
| IT | Turbo (IT) | 210.0 | 1248.1 | 44.94 | 262144 / 262144 |
| IT | Turbo (oQ4e) | 211.4 | 1239.7 | 44.94 | 262144 / 262144 |
| IT | Standard full | 211.2 | 1240.9 | 45.01 | 262144 / 262144 |
| oQ4e | Standard full | 213.1 | 1230.0 | 53.29 | 262144 / 262144 |

The maximum-length run used a separate retrieval prompt of 262,112 IDs and a 32-ID generation. The test processed the final ID to check both state offsets, verified finite logits over the full vocabulary at the last position and rejected an over-budget request. This tests one synthetic retrieval per configuration. It does not measure general recall at this length.

The [state test](../checks/gemma4/verify_state.py) also changes rejected siblings at widths of 8, 10, 12, 14 and 16 rows at prefix lengths of 512, 1,023, 1,024 and 32,768. It checks selected scores, hidden state and retained KV. It exercises edits, forks, repeated prompts, cancellation, cache limits and the incremental decoder.

## Data and units

From `metal/` run `python -m results.gemma4` to check the two in-process charts on this page against [timings.csv](gemma4-data/timings.csv). Use `python -m results.gemma4 --out /tmp/gemma-charts` with a new output directory to [render the charts](../results/gemma4.py) using only the Python 3.12 standard library. Run [`python -m results.gemma4_servers`](gemma4-checks.md#comparing-text-servers) for the Gemma server charts in the README.

- [Application timings](gemma4-data/timings.csv) can be regenerated with [the timing tool](gemma4-checks.md#pool-complete-timing-runs). `paired` denotes two passes at offset 0, `single` is the one-pass Japanese full draft and `expanded` covers the six roles. `0+12345` pools both offsets. Group `en` is English. Japanese groups use nominal thousands of 1,024 IDs and an optional `-free` suffix. A group and its subsets must not be added together.
- `first_ids` and `first_s` sum initial reads. `ttft` and `first_body` average initial times in seconds. `later_ttft_ms` and `body_ms` are follow-up medians. `pair_p90_s` and `body_p90_ms` describe the slower end. `wall_s` sums complete turns. `mlx_gib` is a maximum. A blank teacher denotes the original uncalibrated draft.
- [HTTP timings](gemma4-data/http.csv) give seconds for first visible text, complete response and replay. [Context checks](gemma4-data/context.csv) report initial seconds and MLX allocation peaks in bytes.
- [Scores](gemma4-data/scores.csv) and [breakdowns](gemma4-data/score_groups.csv) report means, quantiles, tails and equal draws. `first`, `answer` and `rp` are subsets or aggregates of the cases. `answer` excludes the first prediction. [Conversation counts](gemma4-data/conversation.csv) include all roles, the extra roles, turn subsets and separate offsets. No generated responses are included.
