# Gemma 4 31B server comparison

[日本語](gemma4-ja.md#サーバー間の速度比較) · [Test one setting](gemma4-server-setup.md#check-one-configuration) · [Reproduce all runs](gemma4-server-setup.md) · [In-process measurements](gemma4-results.md) · [Per-turn CSV](gemma4-data/server-turns.csv)

How quickly can a single user start and continue a long Japanese conversation on an M5 Ultra? We measured full responses over a loopback HTTP stream. The same client opened every conversation. Each server then saw its own previous answers.

- [Same target weights](#same-target-weights) compares 16 configurations on the original files, with 60 replies per configuration and input.
- [Fastest measured configurations](#fastest-measured-configurations) picks one setting per runtime on the standard IT 32K task. It allows different model files and quantization.
- [Draft activity](#draft-activity), [output checks](#output-checks) and [method](#measurement-protocol) explain what the servers actually did.

## Same target weights

On **Heretic ARA oQ4e at 32K**, Muse Standard streamed visible text at **85.85 tok/s** and Muse Turbo at **92.19 tok/s**. Starting a new turn took a median of **97.2 ms** and **92.2 ms**, respectively. Check both numbers for interactive use. The time spent reprocessing history can exceed the time spent generating the next answer.

[![One oQ4e 32K target. Opening rate, visible output and time to resume. Selected reply rates in tok/s. MLX-LM 33.54, oMLX auto (VLM) 24.77, oMLX + DFlash-2 24.50, TensorFold 22.65, mlxcel 24.06, Basalt 23.49, MLX-VLM 29.61, Muse Standard 85.85, Muse Turbo 92.19.](gemma4-data/server-same.svg)](gemma4-data/servers.csv)

## Waiting for replies

![First two Japanese replies including the initial read on oQ4e at 32K. Mean times in seconds for MLX-LM 53.19, oMLX auto 35.05, TensorFold 31.46, Muse Standard 13.72 and Muse Turbo 13.41. Alternative oMLX and TensorFold settings are also shown.](gemma4-data/server-wait.svg)

**oQ4e, 32K.** Lower times are better. First text, two replies and five replies are means over 12 conversations. Later text covers all 48 follow-ups. Cached input is the share of those follow-up prompt tokens the server reported reusing. A hit can still require substantial work to restore the cache.

| Configuration | First text (s) | Later p50 (ms) | Later p90 (ms) | Two replies (s) | Five replies (s) | Cached input | Chars/reply |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLX-LM | 24.73 | 23,841.6 | 24,020.7 | 53.19 | 131.91 | 0.00% | 131.3 |
| oMLX text · 24 GB | 24.11 | 6,923.9 | 8,696.7 | 39.24 | 69.25 | 83.71% | 130.3 |
| oMLX text · 48 GB | 23.82 | 2,258.9 | 4,782.4 | 35.07 | 51.29 | 99.64% | 131.8 |
| oMLX auto (VLM) | 23.83 | 2,247.1 | 4,764.4 | 35.05 | 51.20 | 99.64% | 131.8 |
| oMLX + Assistant | 23.81 | 2,201.5 | 4,718.1 | 34.39 | 49.39 | 99.64% | 132.2 |
| oMLX + DFlash | 23.78 | 2,221.6 | 4,765.1 | 34.95 | 50.52 | 99.64% | 134.1 |
| oMLX + DFlash-2 | 23.81 | 2,263.5 | 5,180.2 | 35.66 | 51.53 | 99.65% | 129.1 |
| TensorFold | 24.13 | 293.4 | 577.2 | 31.46 | 43.13 | 99.37% | 133.5 |
| TensorFold + DFlash | 24.33 | 353.3 | 611.2 | 35.47 | 51.58 | 99.37% | 133.5 |
| mlxcel | 92.58 | 617.7 | 9,530.2 | 107.69 | 119.96 | 99.60% | 133.2 |
| Basalt | 24.87 | 442.3 | 463.0 | 32.32 | 44.29 | 99.63% | 139.2 |
| MLX-VLM | 23.87 | 731.6 | 779.1 | 29.89 | 40.48 | 99.64% | 135.9 |
| MLX-VLM + Assistant | 24.90 | 705.7 | 723.5 | 32.39 | 43.87 | 99.64% | 137.8 |
| MLX-VLM + MTP block | 24.92 | 703.7 | 717.3 | 32.17 | 43.08 | 99.65% | 134.0 |
| Muse Standard | 11.64 | 97.2 | 110.3 | 13.72 | 16.69 | 99.65% | 134.0 |
| Muse Turbo | 11.49 | 92.2 | 109.5 | 13.41 | 16.24 | 99.65% | 134.9 |

- **oMLX.** Increasing the text engine's RAM cache from 24 GB to 48 GB raised reuse from 83.71% to 99.64%. The median wait for the next reply to start fell from 6.92 s to 2.26 s. Once text started, the rates were 24.75 and 24.76 tok/s. Auto selected the VLM engine for both targets.
- **MLX-LM.** The server reported zero cached tokens on all 144 follow-ups across the three inputs. With thinking disabled, the next prompt rewrites the last four tokens of the preceding generation prompt. The [seeded server path](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/server.py#L1072-L1148) stores the prompt plus generated IDs. Reusing that entry would need a [partial rollback](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/cache.py#L1652-L1675). Gemma's [local layers](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/gemma4_text.py#L669-L687) use a [rotating cache that cannot be trimmed once full](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/cache.py#L544-L549). This result concerns this server version, template and request path.
- **TensorFold.** The server resumed long prefixes. With DFlash, 60 of 60 answers on this input matched the default server text byte for byte. The two runs delivered 22.65 tok/s with default copy proposals and 15.48 tok/s with DFlash.
- **Muse.** Both profiles used an in-memory session. All 120 answers in this table's two Muse rows matched the corresponding [in-process conversation test](gemma4-results.md#six-japanese-roles-on-oq4e) by prompt ID hash, visible text hash and generated ID count. The two benchmarks use different clocks and token counts.
- **MLX-VLM.** At this length, projecting the draft as a block raised the observed rate from 25.60 to 26.20 tok/s. The same server without a draft reached 29.61 tok/s and finished two replies in 29.89 s.
- **mlxcel.** The 32K opening ran at 354 tok/s even though the follow-up started in 618 ms at the median. Startup reported Apple GPU (Metal) and the runtime logged a 262,144-token sampler with the requested temperature and top-p. The [upstream benchmark](https://github.com/lablup/mlxcel/blob/v0.10.0-rc.1/docs/benchmarks.md) uses different timing boundaries.

## Input and output rates

![Input and visible reply rates over HTTP for IT at 32K and oQ4e at 16K and 32K. On oQ4e at 32K the visible rates in tok/s were MLX-LM 33.54, oMLX auto 24.77, TensorFold 22.65, Muse Standard 85.85 and Muse Turbo 92.19.](gemma4-data/server-rates.svg)

**Tokens per second.** Higher is better. Input divides the opening prompt tokens by time to the first visible text. Output counts visible tokens after that text starts, through stream completion. Each opening contributes once to the input rate. All five turns contribute to the output rate.

| Configuration | IT 32K in | IT 32K out | oQ4e 16K in | oQ4e 16K out | oQ4e 32K in | oQ4e 32K out |
|---|---:|---:|---:|---:|---:|---:|
| MLX-LM | 1,331 | 35.48 | 1,488 | 35.61 | 1,325 | 33.54 |
| oMLX text · 24 GB | 1,363 | 25.87 | 1,508 | 30.23 | 1,359 | 24.75 |
| oMLX text · 48 GB | 1,378 | 25.86 | 1,506 | 30.20 | 1,375 | 24.76 |
| oMLX auto (VLM) | 1,377 | 25.83 | 1,506 | 30.22 | 1,375 | 24.77 |
| oMLX + Assistant | 1,380 | 28.36 | 1,507 | 35.38 | 1,376 | 27.80 |
| oMLX + DFlash | 1,380 | 26.11 | 1,510 | 28.58 | 1,378 | 25.80 |
| oMLX + DFlash-2 | 1,381 | 24.74 | 1,511 | 27.76 | 1,376 | 24.50 |
| TensorFold | 1,358 | 23.34 | 1,472 | 23.73 | 1,358 | 22.65 |
| TensorFold + DFlash | 1,348 | 15.47 | 1,461 | 17.52 | 1,346 | 15.48 |
| mlxcel | 354 | 24.81 | 382 | 26.98 | 354 | 24.06 |
| Basalt | 1,328 | 24.36 | 1,499 | 28.76 | 1,317 | 23.49 |
| MLX-VLM | 1,383 | 31.03 | 1,504 | 33.72 | 1,373 | 29.61 |
| MLX-VLM + Assistant | 1,321 | 24.88 | 1,459 | 31.83 | 1,315 | 25.60 |
| MLX-VLM + MTP block | 1,322 | 25.46 | 1,455 | 32.50 | 1,315 | 26.20 |
| Muse Standard | 2,850 | 90.30 | 3,059 | 89.67 | 2,814 | 85.85 |
| Muse Turbo | 2,885 | 93.90 | 3,111 | 96.43 | 2,852 | 92.19 |

The [same-weight summary](gemma4-data/servers.csv) includes all 2,880 replies. It also gives stream duration, total tokens and the separate rate for the three free-form turns per conversation.

## Fastest measured configurations

![Fastest measured reply rates per runtime on IT at 32K, in tok/s. Muse Turbo 93.90, MLX-LM 35.48, llama.cpp Q4_0 · batch 8K 34.20, MLX-VLM · A8, step 4K 31.07, oMLX Assistant · block 2 29.06, Basalt PV · Q3, row, direct 26.64, mlxcel 24.81, TensorFold · direct 23.41.](gemma4-data/server-fastest.svg)

For each runtime, we ranked all its complete, eligible **IT 32K** runs by visible reply tokens per second. The 44 candidates include the original 16 IT rows above. We kept every reply, including short answers and missed instructions. Input, wait and completion times use the exact configuration selected for output. **MLX-LM** was the fastest measured alternative to Muse at 35.48 tok/s. Close results can switch order with the seed, response mix and machine load.

| Selected configuration | Target | Input tok/s | Reply tok/s | First text (s) | Later p50 (ms) | Later p90 (ms) | Two replies (s) | Five replies (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Turbo | MLX 4-bit | 2,885 | 93.90 | 11.36 | 88.7 | 99.1 | 13.15 | 15.81 |
| MLX-LM | MLX 4-bit | 1,331 | 35.48 | 24.61 | 23,735.1 | 23,903.7 | 52.63 | 130.43 |
| llama.cpp Q4_0 · batch 8K | GGUF Q4_0 | 938 | 34.20 | 34.92 | 688.1 | 704.1 | 40.31 | 49.35 |
| MLX-VLM · A8, step 4K | MLX 4-bit | 1,520 | 31.07 | 21.55 | 702.4 | 718.4 | 26.89 | 36.66 |
| oMLX Assistant · block 2 | MLX 4-bit | 1,379 | 29.06 | 23.76 | 2,245.5 | 4,866.5 | 33.90 | 48.38 |
| Basalt PV · Q3, row, direct | PV-MACaQ 3.2 bpw | 568 | 26.64 | 57.64 | 786.4 | 814.4 | 64.03 | 74.83 |
| mlxcel | MLX 4-bit | 354 | 24.81 | 92.43 | 611.5 | 9,439.5 | 106.93 | 118.58 |
| TensorFold · direct | MLX 4-bit | 1,359 | 23.41 | 24.11 | 342.0 | 588.7 | 30.97 | 42.14 |

### Which settings were compared

Each series has 30 replies. **Free** pools turns 1, 2 and 4 across both series. **Two** gives the mean time to finish two replies, including the opening read. **Cached** covers only the 48 follow-up prompts, as reported by the server. The bold rate determines which configuration appears above. All speed columns are in tok/s. For oMLX and MLX-VLM, block sizes include one mandatory target token. All llama.cpp rows use the same Q4_0 target. **F16** and **Q8** refer to the Assistant. **MTP** uses greedy draft proposals, **prob** samples the draft and uses rejection sampling. The number following either counts the maximum proposed tokens. **4K** and **8K** on llama.cpp rows refer to the logical batch size, with half that many tokens per physical batch. `A8, step 4K` requests INT8 matrix multiplication where supported and a 4,096-token prefill step.

| Configuration | Client engine | Reply | Series A | Series B | Free | Two (s) | Cached |
|---|---|---:|---:|---:|---:|---:|---:|
| Muse Turbo | `turbo` | **93.90** | 93.72 | 94.10 | 91.16 | 13.15 | 99.66% |
| Muse Standard | `standard` | 90.30 | 89.71 | 90.89 | 87.68 | 13.31 | 99.66% |
| MLX-LM | `mlx-lm` | **35.48** | 35.47 | 35.48 | 35.59 | 52.63 | 0.00% |
| MLX-LM · A8, step 4K | `mlx-lm-a8` | 35.46 | 35.47 | 35.45 | 35.52 | 48.21 | 0.00% |
| llama.cpp Q4_0 · batch 8K | `llama-q4-8192` | **34.20** | 34.20 | 34.21 | 34.22 | 40.31 | 99.65% |
| llama.cpp Q4_0 · batch 4K | `llama-q4-4096` | 34.20 | 34.21 | 34.19 | 34.22 | 40.22 | 99.65% |
| llama.cpp · Q4_0 | `llama-q4` | 34.13 | 34.12 | 34.13 | 34.15 | 44.83 | 99.64% |
| llama.cpp · Q8 prob 2 | `llama-q4-mtpq8-2-prob` | 33.94 | 34.17 | 33.71 | 33.38 | 44.76 | 99.65% |
| llama.cpp · Q8 prob 1 · 4K | `llama-q4-mtpq8-1-4096-prob` | 33.91 | 33.84 | 33.97 | 33.63 | 40.56 | 99.64% |
| llama.cpp · Q8 MTP 1 | `llama-q4-mtpq8-1` | 33.88 | 33.91 | 33.85 | 33.59 | 44.85 | 99.65% |
| llama.cpp · F16 prob 1 | `llama-q4-mtp1-prob` | 33.48 | 33.65 | 33.32 | 32.98 | 45.17 | 99.63% |
| llama.cpp · Q8 prob 2 · 8K | `llama-q4-mtpq8-2-8192-prob` | 32.82 | 33.00 | 32.65 | 32.29 | 40.72 | 99.64% |
| llama.cpp · Q8 MTP 3 | `llama-q4-mtpq8` | 30.78 | 31.14 | 30.43 | 29.87 | 45.50 | 99.64% |
| llama.cpp · Q4_0 · KV8 | `llama-q4-kv8` | 30.56 | 30.58 | 30.54 | 30.57 | 45.68 | 99.64% |
| llama.cpp · F16 MTP 3 | `llama-q4-mtp` | 30.23 | 30.63 | 29.84 | 29.34 | 45.57 | 99.64% |
| MLX-VLM · A8, step 4K | `mlx-vlm-a8` | **31.07** | 31.08 | 31.06 | 31.84 | 26.89 | 99.66% |
| MLX-VLM | `mlx-vlm` | 31.03 | 30.99 | 31.07 | 31.83 | 28.96 | 99.66% |
| MLX-VLM + Assistant (3) | `mlx-vlm-mtp3` | 25.99 | 25.88 | 26.10 | 25.45 | 31.51 | 99.66% |
| MLX-VLM + MTP block | `mlx-vlm-block` | 25.46 | 25.45 | 25.47 | 24.52 | 31.89 | 99.65% |
| MLX-VLM + Assistant | `mlx-vlm-mtp` | 24.88 | 24.90 | 24.86 | 24.30 | 31.99 | 99.65% |
| oMLX Assistant · block 2 | `omlx-assistant2` | **29.06** | 28.88 | 29.25 | 28.84 | 33.90 | 99.65% |
| oMLX Assistant · block 3 | `omlx-assistant3` | 28.81 | 29.06 | 28.55 | 28.42 | 33.97 | 99.65% |
| oMLX + Assistant | `omlx-assistant` | 28.36 | 28.13 | 28.59 | 27.74 | 33.73 | 99.66% |
| oMLX + DFlash | `omlx-dflash` | 26.11 | 25.76 | 26.45 | 25.50 | 34.55 | 99.65% |
| oMLX text · 24 GB | `omlx` | 25.87 | 25.90 | 25.85 | 25.87 | 38.52 | 83.73% |
| oMLX text · 48 GB | `omlx-text` | 25.86 | 25.86 | 25.86 | 25.89 | 34.26 | 99.66% |
| oMLX auto (VLM) | `omlx-vlm` | 25.83 | 25.86 | 25.81 | 25.85 | 34.30 | 99.66% |
| oMLX + DFlash-2 | `omlx-dflash2` | 24.74 | 24.78 | 24.69 | 24.12 | 34.90 | 99.65% |
| Basalt PV · Q3, row, direct | `basalt-pv-q3-row-none` | **26.64** | 26.66 | 26.61 | 26.56 | 64.03 | 99.65% |
| Basalt PV · Q3, direct | `basalt-pv-q3-none` | 26.50 | 26.47 | 26.53 | 26.40 | 60.48 | 99.65% |
| Basalt PV · Q3, row | `basalt-pv-q3-row` | 26.17 | 26.17 | 26.16 | 26.12 | 64.27 | 99.65% |
| Basalt PV · row, direct | `basalt-pv-row-none` | 26.11 | 26.11 | 26.11 | 26.03 | 64.22 | 99.65% |
| Basalt PV · Q3 | `basalt-pv-q3` | 26.02 | 26.03 | 26.01 | 25.98 | 60.53 | 99.65% |
| Basalt PV · direct | `basalt-pv-none` | 25.83 | 25.85 | 25.81 | 25.75 | 60.53 | 99.65% |
| Basalt PV · row | `basalt-pv-row` | 25.51 | 25.55 | 25.48 | 25.49 | 64.39 | 99.65% |
| Basalt · PV 3.2 bpw | `basalt-pv` | 25.46 | 25.47 | 25.45 | 25.40 | 60.53 | 99.64% |
| Basalt · direct | `basalt-none` | 24.80 | 24.82 | 24.79 | 24.73 | 31.43 | 99.64% |
| Basalt · shared KV | `basalt-row` | 24.58 | 24.59 | 24.57 | 24.62 | 31.89 | 99.65% |
| Basalt | `basalt` | 24.36 | 24.50 | 24.21 | 24.34 | 31.63 | 99.64% |
| mlxcel | `mlxcel` | **24.81** | 25.01 | 24.62 | 24.82 | 106.93 | 99.61% |
| mlxcel · INT8 KV | `mlxcel-kv8` | 16.14 | 16.14 | 16.14 | 16.17 | 129.64 | 99.91% |
| TensorFold · direct | `tensorfold-direct` | **23.41** | 23.39 | 23.42 | 23.43 | 30.97 | 99.37% |
| TensorFold | `tensorfold` | 23.34 | 23.40 | 23.29 | 23.36 | 31.02 | 99.37% |
| TensorFold + DFlash | `dflash` | 15.47 | 15.49 | 15.44 | 14.98 | 35.06 | 99.37% |

[Selected rows](gemma4-data/server-fastest.csv) · [All IT variants](gemma4-data/server-variants.csv) · [Checkpoints and launch options](gemma4-server-setup.md)

For Basalt PV, **Q3** denotes the dedicated 3-bit decode kernel, **row** stores each global KV head in one shared row and **direct** turns off speculative requests. All eight combinations use the same PV files.

**llama.cpp** had a near tie. With a logical batch of 8,192 tokens and a 4,096-token physical batch, it delivered 34.204 tok/s. The 4,096/2,048 setting delivered 34.197 tok/s, and finished two replies in 40.22 s versus 40.31 s. Ranking uses unrounded rates. Both settings used Q4_0 and no draft. The fastest Assistant run reached 33.94 tok/s.

**Basalt** illustrates the trade-off at 32K. Switching from the original MLX target with speculation disabled to PV with Q3, shared rows and speculation disabled raised the reply rate from 24.80 to 26.64 tok/s. Opening speed fell from 1,329 to 568 tok/s. The two-reply mean increased from 31.43 to 64.03 s.

Fast text generation and fast completion can favor different settings. For MLX-LM, requesting INT8 matrix multiplication and a 4,096-token prefill step cut the two-reply mean from 52.63 to 48.21 s. Its reply rate moved from 35.48 to 35.46 tok/s. The chart therefore keeps the default. Treat that 0.02 tok/s difference as a practical tie.

We selected from the settings tested here. Short trials on a subset of these prompts informed the choice of candidates. They do not enter the figures. The two series compare the candidates on this task and do not establish a global optimum or predict speed on unseen prompts. Different weights can change the answers, their lengths, the ease of predicting subsequent tokens and the amount of history that the next request has to read.

## Output checks

These checks describe the **selected IT runs**. They help spot short or incomplete replies. They cannot establish equal quality. Characters count all Unicode code points in the returned content, including whitespace. A literal match can occur inside a denial or a quote, and a correct paraphrase can miss it. The prompts ask for 120–200 Japanese characters, a specific first-person form and a change to one remembered detail.

| Configuration | Visible tokens | Characters | 120–200 / 60 | First-person term / 60 | Changed term / 12 | Both terms / 12 | Stop / 60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Turbo | 4,669 | 7,684 | 50 | 60 | 12 | 12 | 60 |
| MLX-LM | 4,700 | 7,669 | 46 | 57 | 12 | 12 | 60 |
| llama.cpp Q4_0 · batch 8K | 4,874 | 8,128 | 53 | 54 | 12 | 12 | 60 |
| MLX-VLM · A8, step 4K | 4,649 | 7,626 | 47 | 58 | 11 | 11 | 60 |
| oMLX Assistant · block 2 | 4,661 | 7,604 | 40 | 58 | 12 | 12 | 60 |
| Basalt PV · Q3, row, direct | 4,548 | 7,515 | 38 | 55 | 12 | 12 | 60 |
| mlxcel | 4,628 | 7,566 | 43 | 58 | 12 | 11 | 60 |
| TensorFold · direct | 4,720 | 7,735 | 49 | 58 | 12 | 12 | 60 |

On the final reply we counted literal mentions of the changed detail and of both that detail and an unchanged one. See the [literal search terms](../checks/gemma4/compare_servers.py) and [six roles](../checks/gemma4/examples.py). The [separate reading of Muse replies](gemma4-results.md#reading-the-conversations) discusses character voice, speaking on the user's behalf and other failures that a string check can miss. No quality score was used to select a winner.

## Draft activity

A requested draft can be disabled or stop early. The table uses server logs or per-response counters. **Active** counts replies with recorded speculative activity. This table excludes the warm-up. Rows with 180 replies cover all three inputs, and rows with 60 cover IT 32K only. Engines differ in what counts as a proposal or an accepted token. These counts confirm the execution path, and are unsuitable for ranking accuracy across engines.

| Configuration | Active | Proposed | Accepted | Replies parked |
|---|---:|---:|---:|---:|
| oMLX + Assistant | 180/180 | 22,506 | 7,024 | — |
| oMLX + DFlash | 180/180 | 10,141 | 2,534 | 34 |
| oMLX + DFlash-2 | 180/180 | 8,586 | 1,559 | 72 |
| TensorFold | 8/180 | 150 | 10 | — |
| TensorFold + DFlash | 180/180 | 13,604 | 3,347 | — |
| MLX-VLM + Assistant | 180/180 | 23,613 | 7,172 | — |
| MLX-VLM + MTP block | 180/180 | 23,151 | 7,152 | — |
| oMLX Assistant · block 2 | 60/60 | 3,018 | 1,682 | — |
| oMLX Assistant · block 3 | 60/60 | 5,224 | 2,113 | — |
| MLX-VLM + Assistant (3) | 60/60 | 5,276 | 2,105 | — |
| llama.cpp · F16 MTP 3 | 60/60 | 7,734 | 2,391 | — |
| llama.cpp · Q8 MTP 3 | 60/60 | 7,746 | 2,387 | — |
| llama.cpp · Q8 MTP 1 | 60/60 | 3,170 | 1,769 | — |
| llama.cpp · F16 prob 1 | 60/60 | 3,373 | 1,843 | — |
| llama.cpp · Q8 prob 2 | 60/60 | 5,418 | 2,272 | — |
| llama.cpp · Q8 prob 1 · 4K | 60/60 | 3,345 | 1,843 | — |
| llama.cpp · Q8 prob 2 · 8K | 60/60 | 5,672 | 2,307 | — |

- **oMLX.** The newer DFlash-2 checkpoint is distinct from z-lab DFlash. With DFlash-2, oMLX paused speculative work during 72 of 180 responses. All of those turns remain in the measured times. The Google Assistant uses the separate VLM MTP path. On oQ4e at 32K, Assistant, DFlash and DFlash-2 delivered 27.80, 25.80 and 24.50 tok/s, respectively.
- **MLX-VLM.** All MLX-VLM rows use a [local adapter for text](../checks/gemma4/serve_mlx_vlm.py). The string form of a system message avoids a trailing space added by the list form. In a short 32K test, setting the checkpoint guard to four tokens raised reuse from 30,720 to 32,764 tokens. The base and Assistant rows use upstream verification. The **block** row also changes how the target projects the proposed positions. A check on the same hidden states found one different walk out of 114 at 2K and none out of 86 at 32K, including warm-ups. This diagnostic was off when timing. The [argmax-only shortcut](https://huggingface.co/jdfelo/gemma-4-31B-v2-MLX-4bit/blob/main/patch_mlx_vlm_fast_verify.py) does not implement the requested sampling.
- **Basalt.** The Assistant loaded in a separate test. Its [prompt-length gate](https://github.com/goodmai/basalt/blob/v0.26.0/Sources/BasaltInference/GenerationPlan.swift#L188-L190) and the launch log restrict MTP to 8,192 tokens. We report no 32K MTP result. The server can also propose tokens by looking up earlier text. We checked its per-request temperature, top-p, top-k and min-p, as well as returned text hashes and token counts. The aggregate counters include warm-up. For default Basalt on IT the two processes reported 47 acceptances out of 640 lookup proposals. All direct runs recorded zero proposals.
- **llama.cpp.** The server reported accepted and proposed counts in both the stream timings and its slot logs. We checked their agreement and the absence of context truncation. The build flagged control-token metadata on IDs 1 and 50 when loading the main GGUF and treated them as control tokens.
- **TensorFold.** The default server attempted copy proposals on only 8 of the 180 replies. DFlash tried every reply. The direct run had no proposals.
- **Muse.** Startup logs confirmed the same native build, 2,560-token prefill steps, mixed INT8 and BF16 KV, the [Japanese Assistant and full-vocabulary target sampling](gemma4-runtime.md) for both profiles. The session cache allowed two entries and 24 GiB. Standard used the original Japanese draft. Turbo used calibration for the measured target, with mixed-byte projection active on oQ4e only. The HTTP stream has no draft acceptance counter. The [in-process timings](gemma4-results.md) count raw generated IDs on another clock.

## Additional checks outside the charts

The **two-reply** diagnostics below used the first role at offset zero. We excluded them from both comparisons. A separate engine could not be run locally.

- **mlxcel MTP.** With the BF16 Assistant forced on, we observed 71 accepted draft tokens out of 258, 24.59 visible tok/s and 190.69 s for both IT 32K replies. The follow-up reused zero prompt tokens. At top-p 0.95 this version uses [argmax after the first token](https://github.com/lablup/mlxcel/blob/v0.10.0-rc.1/docs/speculative-acceptance.md#L69-L89) even with a seed. We excluded that sampling path.
- **llama.cpp.** With a [Heretic ARA Q8_0 GGUF](https://huggingface.co/mradermacher/gemma-4-31b-it-heretic-ara-GGUF/tree/015c618ac08ebaa8d7ef4a56d128d12175783b5e) and the oQ4e 32K prompts we measured 24.18 tok/s without a draft and 23.45 with the F16 Assistant. The two draft settings returned the same answers on this pair. This file differs from the oQ4e MLX checkpoint.
- **R.E.V.I.S. / Q.E.L.V.A.R.I.** The [Q4T pack](https://huggingface.co/mavis-ai/Gemma4-31B-Q4T) is for the dedicated engine. The test machine had no installed, activated copy. We made no [purchase](https://mavis-ai.co.jp/ja/buy/revis/) or [activation](https://mavis-ai.co.jp/en/revis/docs/). No external speed figure was substituted.

## Measurement protocol

All runs used an 80-core M5 Ultra with 256 GiB, macOS 27.0, one local server under test and one active client. The client sent a new HTTP request over loopback for every turn. It requested streaming and usage, kept the entire conversation and waited for `[DONE]`. Server startup, one short warm-up, local preparation of the messages and scoring after the request are outside the timer. Request upload, server processing and delivery of events are inside.

- The same-weight comparison used **identical target files** for each input. [The model lock](../optimizations/gemma4/models.lock.json) identifies [IT, the standard 4-bit model](https://huggingface.co/mlx-community/gemma-4-31b-it-4bit/tree/696d436c404745a59f30e4939a658162b0a9e57f) and [oQ4e, the mixed-bit Heretic ARA model](https://huggingface.co/exalandru/Gemma-4-31B-IT-Heretic-ARA-oQ4e/tree/49d179fea29595c52fba7565f05e9b33baede25f). The four weight shards per target were shared unchanged. For each input, the client used the corresponding tokenizer and template. For the extra PV-MACaQ and GGUF rows the server used its own assets and the client used the original IT tokenizer and template for counting.
- Each cell has **six synthetic Japanese roles, two seed offsets and five turns** per role and offset. [The same prompts](../checks/gemma4/examples.py) start each conversation. Every runtime then sees its own previous answers. Turns 1, 2 and 4 are free conversation. Turns 3 and 5 change a fact and test recall. The prompt asks for 120–200 characters each time. We keep all replies regardless of length or compliance.
- Sampling requests use temperature 0.8, top-p 0.95, top-k 0, thinking off and a 2,048-token cap. For role `i` and turn `t`, both zero-based, the seed is `382271 + 35*i + k + offset + t` with `k` in {16, 32} and `offset` in {0, 12345}. Identical seed numbers do not imply identical samplers, draws or text. We reversed engine order for the second series within each measurement group. Each series starts a fresh server process per runtime, target and prompt length.
- The [client](../checks/gemma4/compare_servers.py) in the Muse environment (Transformers 5.18.0, tokenizers 0.23.3) checks for text, completion status, usage and a final event. The [aggregator](../results/gemma4_servers.py) checks matching initial messages and locally rendered ID hashes across runtimes, prompt counts against server usage, and a complete set of 4,560 replies. A matching count does not verify every internal token or its hidden state.
- **First text** is the time from the start of the HTTP request to the first nonblank content delta. Input rate divides all opening prompt tokens by the sum of those times. It includes server-side tokenization, cache lookup, sampling and the first visible output. The [in-process prefill rate](gemma4-results.md#what-was-measured) ends earlier, when the prompt checkpoint is ready.
- **Visible reply** uses the target tokenizer without special tokens. For each turn, subtract the token count of the text received through that first nonblank delta from the token count of the complete visible answer. Divide the sum of these differences by total elapsed seconds from that delta through `[DONE]`. The servers differ in how they count stop tokens and group text into events. Retokenized text can differ from raw IDs. This client metric excludes hidden stop IDs and the first visible burst. It includes time spent finishing the stream.
- **Two replies** is the mean sum of the first two request times, including reading the prompt and the previous answer. **Five replies** includes all five. **Later text** uses the median and interpolated 90th percentile of the 48 follow-ups. Cached token counts are reported by each server and can use different boundaries. No time between requests is included.

We checked the files against their hashes after timing. Servers reported at most two cached tokens on an opening request. The PV tokenizer vocabulary matched the original IT vocabulary and its template produced the same IDs on 60 reference histories. For Q4_0 we matched all 262,144 vocabulary entries and 514,906 merge rules. An independent [llama.cpp template and tokenization check](https://github.com/ggml-org/llama.cpp/blob/b13865/tools/server/README.md#post-apply-template-apply-chat-template-to-a-conversation) matched the client on all 330 distinct histories in the 660 timed GGUF requests. These are input checks. In a comparison with the default Q4_0 server, 29 of 60 visible responses from the 8,192-token batch run matched byte for byte.

The servers returned `stop` on 4,560 of 4,560 replies. In 4,560 replies the visible prefix through the first nonblank event counted as one token. The two series reuse the same roles and the five turns share context. Differences of a few tenths of a token per second can be noise. The results cover this single-client Japanese workload on this machine. Parallel clients, English, different histories or other hardware can give different results.

## Tested configurations

| Label | Software and execution | Prompt reuse |
|---|---|---|
| Muse Standard | This fork, MLX 0.33.0, [original Japanese Assistant](gemma4-runtime.md) | Named session, in-memory KV |
| Muse Turbo | Same build and MLX, Japanese Assistant [calibrated on the target shown](gemma4.md#turbo) | Same session policy |
| MLX-LM | [0.32.2](https://github.com/ml-explore/mlx-lm/releases/tag/v0.32.2), MLX 0.33.0, `mlx_lm.server`, no external draft | Default 2,048-token prefill step, 10 prompt entries |
| oMLX text | [0.8.9](https://github.com/jundot/omlx/releases/tag/v0.8.9), MLX 0.32.5, [its pinned MLX-LM](https://github.com/ml-explore/mlx-lm/tree/0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d), explicit text engine, no external draft | 24 GB or 48 GB hot cache, RAM only |
| oMLX auto (VLM) | Same version, automatic engine selection with [its pinned MLX-VLM](https://github.com/Neywa-Labs/mlx-vlm/tree/36494b42c7676081aa3c14878b3175b90c2fedf4), text requests, no external draft | 48 GB hot cache, RAM only |
| oMLX + Assistant | Auto with [Google's Assistant in BF16](https://huggingface.co/mlx-community/gemma-4-31B-it-assistant-bf16/tree/28e92270316e89288579ec59c17939541d9ca433) via VLM MTP | 48 GB hot cache, RAM only |
| oMLX + DFlash | Auto with the DFlash drafter below, adaptive depth, 36 linear layers of the draft quantized to 4 bits in groups of 64 at load | 48 GB hot cache, RAM only |
| TensorFold | [1.5.2](https://github.com/ashhart/TensorFold/releases/tag/v1.5.2), native macOS arm64 build, default copy proposals | 24 GiB prompt cache |
| TensorFold + DFlash | Same TensorFold binary with [z-lab's 31B DFlash drafter](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash/tree/eabd648301ce28583cc14757912e5e0f84e152e1) | Same cache policy |
| oMLX + DFlash-2 | Auto with [seudonym's DFlash-2](https://huggingface.co/seudonym/gemma-4-31B-it-DFlash2-MLX/tree/fbfd0da9195bd9f7c5c35f5a4be4ad87fd8802c9), adaptive blocks up to 8, 47 linear layers loaded at 4 bits in groups of 64 | 48 GB hot cache, RAM only |
| mlxcel | [0.10.0-rc.1](https://github.com/lablup/mlxcel/releases/tag/v0.10.0-rc.1), native batched server, one slot, no MTP | 24 GiB prompt cache, default or INT8 KV |
| MLX-VLM | [0.8.6](https://pypi.org/project/mlx-vlm/0.8.6/), MLX 0.33.0, text adapter, no draft or BF16 Google Assistant | RAM checkpoints, last four input IDs held back for reuse |
| MLX-VLM + block | Same Assistant and block size 4, local full-vocabulary block projection with position-keyed sampling | Same checkpoints |
| Basalt | [0.26.0](https://github.com/goodmai/basalt/releases/tag/v0.26.0), text via REST, automatic lookup proposals, shared-row and direct variants tested separately | 24 GiB, message boundaries enabled |
| Basalt PV | [3.2 bpw PV-MACaQ](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX/tree/95b457703ae32c3dfd760b74bde3f8e6436f4197) from the QAT checkpoint, 3-bit MLP and 4-bit attention and embeddings | Same Basalt cache policy |
| llama.cpp | [b13865](https://github.com/ggml-org/llama.cpp/releases/tag/b13865), [IT Q4_0 GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/tree/c1ac76e99d5513b141e8adde7288b85c3f9c32ec), flash attention, one slot, optional Assistant | Prompt reuse on, 24 GiB cache limit |

## Reproduce the comparison

See the [separate setup and launch guide](gemma4-server-setup.md) for versions, hashes, cache parameters, draft options and the full run matrix. The [per-turn CSV](gemma4-data/server-turns.csv) contains counts, times and hashes only. Run the following in `metal/` with Python 3.12 to verify the charts, rates, selection and tests offline.

```sh
python -m results.gemma4_servers
python -m unittest checks.gemma4.test_compare_servers
```
