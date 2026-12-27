# Glimmer performance on M5 Ultra

> **Meta rc6 benchmark.** See [rc7 compatibility checks](rc7.md) for the current release.

[Interactive comparison](results/compare.html) · [All tables and ranges](results/README.md) · [Protocol and commands](protocol.md) · [Source data](data/README.md) · [Previous single trials](data/history/README.md)

**Turbo finished eight concurrent requests in 9.82 seconds** on a cached 512K document. Including the initial read, median times were 303.43 s for Turbo, 447.28 s for Exact and 637.71 s for Meta.

Tests used one 80-core M5 Ultra with 256 GiB, Glimmer 1.5 30B Metal INT4 Text + Vision, text inputs, low effort, temperature 1, top_p 0.95 and top_k 64. All servers allowed eight concurrent requests. Fixed tests generate 256 tokens per reader, even after an end-of-turn token. [Japanese role play](#japanese-role-play) stops naturally or at the limit.

## Registered document, eight simultaneous questions

Each cell reports the median across **five sets**. The main 512K comparison uses the same one-output registration on all three runtimes. Each set includes a fresh owner and eight named readers asking new questions. The 40 question endings and seeds differ. Every 512K reader reused 524,275 of 524,288 positions. The group processed only 104 new tokens. Timing includes the full HTTP payload and cache restoration. The text of the common document still crosses the loopback interface every time.

| 512K, eight readers | Meta rc6 | Exact | Turbo |
|---|---:|---:|---:|
| All done, s [min–max] | 47.09 [44.41–48.44] | 37.22 [35.13–37.54] | 9.82 [9.34–10.25] |
| Matched speedup over rc6 | 1 | 1.27× [1.24–1.38] | 4.74× [4.59–5.04] |
| Speedup including registration | 1 | 1.42× | 2.09× |
| Aggregate decode, tokens/s | 47.4 | 55.4 | 215.4 |
| Mean per reader, tokens/s | 7.47 | 7.76 | 31.86 |
| Throughput from submission, tokens/s | 43.5 | 55.0 | 208.5 |
| Mean time to first nonempty event, s | 8.36 | 1.82 | 0.60 |
| Mean wait for visible answer, s | 24.82 | 18.56 | 3.97 |
| Responses with visible text | 39/40 | 39/40 | 38/40 |
| Peak process footprint, GiB | 135.3 | 11.7 | 18.5 |

Time ratios are calculated within matching sets before taking the median. They can differ from ratios of displayed medians. Answer time includes only readers who reached text. The clock starts at the group gate, before prompt transfer. Each line below shows one reader. The open circle marks first answer text.

![Eight readers in each of five trials, with first events, answer starts and completion](results/readers.svg)

For 512K, rc6 cannot start with eight saved prefixes and the default temporary slot count. It uses **one saved prefix and one temporary slot**, with a 786,432-position limit. The [launcher](../bench/one_capture.py) sets the temporary slot count through the official API. Exact and Turbo use eight of each and a 1,048,576-position limit. The 8K and 64K runs use eight of each on all runtimes, with 327,680 positions for rc6. This difference affects memory and cache restoration. Earlier safety stops and the startup checks are recorded in the [protocol](protocol.md#settings-that-differ). Physical footprint sums the two server processes and is not a measurement of the size of the weights or KV alone.

## The relative order changes with context

| Registered document | Meta rc6, s | Exact, s | Turbo, s | Matched Exact / rc6 speed | Matched Turbo / rc6 speed |
|---|---:|---:|---:|---:|---:|
| 8K | 14.31 | 18.11 | 4.62 | 0.79× | 3.32× |
| 64K | 18.78 | 20.87 | 5.92 | 0.84× | 3.29× |
| 512K | 47.09 | 37.22 | 9.82 | 1.27× | 4.74× |

Exact finished later than rc6 in **all ten** 8K and 64K groups despite earlier mean TTFT. It finished earlier in all five 512K groups. Turbo had the shortest completion time in all 15 groups. The registration protocols differ by length. At 8K and 64K the owner generates 256 tokens and there is a one-reader replay before the group. The extra anonymous 512K control after 256 outputs and a replay took 37.26 s with Exact and 10.02 s with Turbo. The first Turbo 512K named group had mean TTFT 1.48 s versus 0.59–0.60 s in the next four. All five were retained.

![Aggregate decode and completion for registered groups](results/shared.svg)

## One active reader

Fresh workers, five first reads and five same-text replays at each length. Each replay increments the seed by 103 and processes one new position. Startup and model loading are excluded. Initial JIT work, the scheduler and transport are included.

| Input | Runtime | Cold input/s | Cold TTFT s | Cold decode/s | Replay TTFT ms | Replay decode/s |
|---|---|---:|---:|---:|---:|---:|
| 8K | Meta rc6 | 2,253 | 3.64 | 51.7 | 85.5 | 53.6 |
| 8K | Exact | 3,171 | 2.58 | 75.8 | 56.1 | 75.2 |
| 8K | Turbo | 3,429 | 2.39 | 118.4 | 33.7 | 123.0 |
| 64K | Meta rc6 | 1,950 | 33.61 | 42.8 | 148.5 | 59.4 |
| 64K | Exact | 2,812 | 23.31 | 84.2 | 64.5 | 62.9 |
| 64K | Turbo | 3,085 | 21.25 | 96.2 | 39.2 | 112.6 |
| 512K | Meta rc6 | 890 | 588.82 | 27.6 | 673.1 | 27.9 |
| 512K | Exact | 1,286 | 407.73 | 41.8 | 113.8 | 43.6 |
| 512K | Turbo | 1,803 | 290.79 | 61.7 | 79.3 | 67.0 |

![One cold reader](results/solo.svg)

## What happens without sharing

The 512K independent run processes **4,194,304 new input positions**. On replay each person reuses 524,287 positions of their own history. Both conditions have one observation per engine. They cannot establish variance.

| 512K per person | Cold eight, s | Replay eight, s | Cold input/s | Replay aggregate decode/s | Cold / replay peak GiB |
|---|---:|---:|---:|---:|---:|
| Meta rc6 | 4,792.92 | 37.66 | 881 | 59.6 | 125.4 / 124.3 |
| Exact | 3,339.40 | 38.38 | 1,269 | 58.1 | 63.4 / 59.1 |
| Turbo | 2,410.43 | 16.32 | 1,752 | 127.2 | 69.3 / 69.5 |

In trial 0 the independent cold time divided by registration plus the shared wave was **7.47× for rc6, 7.50× for Exact and 7.68× for Turbo**. These are savings from sharing a document **within each engine**. The direct Turbo-to-Meta comparison for eight independent cold inputs is 1.99×. With a separate 256-output owner substituted at the matching trial index, the median charged 512K times across five sets are 647.68, 450.69 and 304.15 s respectively.

![Registration included and excluded](results/cost.svg)

On 64K independent documents Turbo's first reader received an event at 21.31 s while the last received one at 171.59 s. The earlier reader could finish while others were still waiting. Dividing all post-first IDs by that long interval gives only 13.1 tokens/s, despite finishing the entire group in 177.50 s versus 211.07 for Exact and 289.22 for rc6. The personal replay measured 328.3 tokens/s for Turbo. The [per-group overlap table](results/README.md#where-streams-overlap) separates client activity from observed worker output. This test cannot recover GPU matrix dimensions.

![First reader and other arrivals on eight independent 64K inputs](results/private.svg)

## Japanese role play

Four scenes, three seeds each. The 16,384-ID ceiling allowed all 36 requests to stop naturally. The visible answer arrives after reasoning. Outputs and lengths differ, so a change in response time includes the effect of generating different text.

| Runtime | First event s | First answer s [min–max] | Finish s | Generated IDs | Required terms | Literal final ？ |
|---|---:|---:|---:|---:|---:|---:|
| Meta rc6 | 3.67 | 11.33 [4.70–14.8] | 12.18 | 491.5 | 12/12 | 11/12 |
| Exact | 2.61 | 7.41 [5.69–11.6] | 8.01 | 460.5 | 12/12 | 11/12 |
| Turbo | 2.41 | 5.47 [2.88–7.39] | 5.71 | 441.5 | 12/12 | 9/12 |

All five punctuation failures had closing marks after the question mark. They remain failures of the literal check. Each custom runtime reached answer text sooner than rc6 in 11 of 12 paired scenes. These are small prompt-following checks. They do not establish parity in reasoning, prose quality, or tool use. See [output compatibility](compatibility.md).

![Natural answers and completion](results/rp.svg)

## Reproduce or audit

- [Build and load the model](build.md), then [run the benchmark or regenerate without a GPU](protocol.md#run-the-workload). Open `docs/results/compare.html` locally to filter times and rates.
- [102 launches, 262 intervals and 1,109 requests](data/README.md) include registration controls. One extra RP attempt stopped on a measurement check and is excluded. No accepted run showed a pressure transition or swap growth. The largest observed process footprint was 136.15 GiB.
- [Per-request timings and token counts](results/individual.csv) · [trial windows](results/waves.csv) · [pairwise rates and timings](results/pairs.csv) · [paired ratios](results/ratios.csv) · [all ranges](results/summary.csv) · [historical controls and interrupted attempts](data/history/README.md).
