# Output compatibility with Meta rc7

[Run the checks](recheck.md) · [Worker hashes](data/rc7/workers.csv) · [rc6 results and counterexamples](compatibility.md)

**Exact matched all 23 responses** from Meta’s official `0.1.0rc7` Mac package in the single-slot test. Use the official server with **one active slot** for comparison. Match the ordered conversation, rendered prompt, model, seed, sampling options and cache state. Changing the slot limit can change the output even with only one client.

**Turbo** prioritizes speed. Its attention arithmetic and speculative decoding can change both the next-token probabilities and the token drawn for a particular seed. [Fixed-history analysis](data/history/README.md#turbo-numerics)

## Generated responses

The [low-effort tests](data/rc7/low.csv) covered Japanese and English writing, four role-play scenes and nine simulated tool requests. Each runtime used the same 23 inputs in the same order within each section.

| Runtime | IDs matching Meta | Correct tool and arguments | Tool call without extra prose |
|---|---:|---:|---:|
| Meta rc7 | Reference | 9/9 | 8/9 |
| Exact | 23/23 | 9/9 | 8/9 |
| Turbo | 0/23 | 9/9 | 6/9 |

Exact matched all 5,230 generated IDs, reasoning, visible text, tool calls, finish reasons and cache counts. No tools were executed. A different sequence alone does not establish lower answer quality. [Per-request digests](data/rc7/low-requests.csv)

A [separate regression test](data/rc7/frozen.csv) compared each build with its own recorded responses. Exact matched 25/25 requests (5,911 IDs) and Turbo matched 25/25 (5,933 IDs). Five requests used one slot and 20 used eight slots, including shared 8K and 128K prompts. The two test sets overlap.

## Scores and sampling

Meta’s distributed worker returns generated IDs. Two instrumented builds replayed those IDs and compared every FP32 score for all **202,048 tokens** and the sampled ID **before** forcing each next token. The reference observer also had to reproduce the official draw. [Score counts](data/rc7/scores.csv)

| Exact test | Matching sequences | Identical score rows | Matching draws |
|---|---:|---:|---:|
| Boundary cases, xhigh, one slot | 3/3 | 409/409 | 409/409 |
| 8K, low, first read, replay and eight simultaneous readers | 10/10 | 2,560/2,560 | 2,560/2,560 |

These results cover only the tested inputs on an 80-core M5 Ultra with 256 GiB. Tests used macOS 27.0, Xcode 27.3, Python 3.12.14, temperature 1, top_p 0.95 and top_k 64. Only text input was tested. The [512K performance figures](performance.md) use rc6.

## Reproduce the checks

[Build both variants and download the model](build.md). From `metal/` in the activated environment, stop any running test server and choose unused output directories.

```sh
python replay_low.py --include-turbo --out .local/checks/rc7-low
python verify_scores.py build
python verify_scores.py run --suite archive --trial vxedge --out .local/checks/rc7-edge
python verify_scores.py run --suite shared --k 8 --out .local/checks/rc7-shared
```

For an existing model, add `--models /path/to/parent` to each inference command. [Additional workloads and diagnostics](recheck.md)
