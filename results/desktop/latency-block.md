# Local inference latency

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Block compares every possible prefix of a generated DSpark block, including keeping only the committed anchor. Its cost includes draft generation for all lengths. Adaptive can also skip an entire future block after several expensive guesses. See [the prefix policy](matrix-methods.md#choosing-after-a-complete-block).

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.328 | 2.049 | 4.492 | 4.604 | Paris |
| cpu-auto | 0.577 | 2.139 | 4.200 | 4.352 | Paris |
| cpu-budget | 0.580 | 2.459 | 4.712 | 4.713 | Paris |
| cpu-block | 0.568 | 2.138 | 4.308 | 4.309 | Paris |
| cpu-block-adaptive | 0.574 | 2.019 | 4.239 | 4.239 | Paris |
| cpu-recent | 0.559 | 2.930 | 5.233 | 5.385 | Paris |
| cpu-budget-recent | 0.559 | 2.117 | 4.355 | 4.508 | Paris |
| cpu-block-recent | 0.551 | 2.006 | 4.399 | 4.399 | Paris |
| cpu-block-recent-adaptive | 0.563 | 2.071 | 4.404 | 4.561 | Paris |
| cuda | 5.853 | 5.960 | 6.197 | 6.213 | Paris |

| Tokens in → out | cpu end s | cpu-auto end s | cpu-budget end s | cpu-block end s | cpu-block-adaptive end s | cpu-recent end s | cpu-budget-recent end s | cpu-block-recent end s | cpu-block-recent-adaptive end s | cuda end s | cpu / cpu-auto | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.833 | 4.088 | 4.791 | 4.580 | 4.348 | 4.492 | 4.294 | 4.112 | 4.173 | 0.561 | 0.94× | 6.83× | 3/3 |
| 26 code → 96 | 5.427 | 3.565 | 3.739 | 3.380 | 3.305 | 3.629 | 3.292 | 3.164 | 3.123 | 0.809 | 1.52× | 6.71× | 3/3 |
| 92 copy → 48 | 3.424 | 2.406 | 2.441 | 2.430 | 2.319 | 2.348 | 2.387 | 2.300 | 2.182 | 0.448 | 1.42× | 7.64× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-auto trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 446.2 | 446.2 | 51.7 | 58.6 | 61.9 | 18.98 | 3.833 | 3.691–3.914 | — |
| cpu-auto | 32 → 64 | 458.7 | 458.7 | 0.0 | 150.1 | 179.9 | 17.27 | 4.088 | 4.076–4.302 | 3/3 |
| cpu-budget | 32 → 64 | 462.3 | 462.3 | 0.1 | 163.1 | 252.3 | 14.63 | 4.791 | 4.622–4.899 | 3/3 |
| cpu-block | 32 → 64 | 458.4 | 458.4 | 0.0 | 167.6 | 196.0 | 15.16 | 4.580 | 4.467–4.829 | 3/3 |
| cpu-block-adaptive | 32 → 64 | 424.0 | 424.0 | 53.7 | 175.4 | 211.2 | 16.56 | 4.348 | 4.106–4.432 | 3/3 |
| cpu-recent | 32 → 64 | 467.0 | 467.0 | 0.0 | 151.3 | 196.4 | 15.48 | 4.492 | 4.484–4.707 | 3/3 |
| cpu-budget-recent | 32 → 64 | 451.2 | 451.2 | 92.7 | 151.0 | 193.6 | 16.35 | 4.294 | 4.269–4.546 | 3/3 |
| cpu-block-recent | 32 → 64 | 437.2 | 437.2 | 73.0 | 129.8 | 185.7 | 17.13 | 4.112 | 4.037–4.288 | 3/3 |
| cpu-block-recent-adaptive | 32 → 64 | 524.9 | 524.9 | 54.2 | 127.8 | 176.7 | 17.27 | 4.173 | 4.129–4.199 | 3/3 |
| cuda | 32 → 64 | 51.3 | 51.3 | 7.8 | 7.9 | 27.3 | 123.56 | 0.561 | 0.553–0.562 | 0/3 |
| cpu | 26 code → 96 | 376.9 | 483.3 | 51.4 | 59.0 | 62.4 | 18.96 | 5.427 | 5.339–5.453 | — |
| cpu-auto | 26 code → 96 | 371.7 | 591.2 | 0.0 | 148.6 | 239.9 | 29.66 | 3.565 | 3.543–3.770 | 3/3 |
| cpu-budget | 26 code → 96 | 412.6 | 543.2 | 0.0 | 229.8 | 290.2 | 28.22 | 3.739 | 3.611–3.896 | 3/3 |
| cpu-block | 26 code → 96 | 374.3 | 492.0 | 0.0 | 222.3 | 240.8 | 31.61 | 3.380 | 3.330–3.549 | 3/3 |
| cpu-block-adaptive | 26 code → 96 | 385.1 | 494.4 | 0.0 | 210.1 | 220.7 | 32.39 | 3.305 | 3.281–3.578 | 3/3 |
| cpu-recent | 26 code → 96 | 372.8 | 504.5 | 0.0 | 141.6 | 176.1 | 29.43 | 3.629 | 3.536–3.665 | 3/3 |
| cpu-budget-recent | 26 code → 96 | 373.2 | 486.5 | 0.0 | 193.8 | 217.9 | 32.81 | 3.292 | 3.260–3.332 | 3/3 |
| cpu-block-recent | 26 code → 96 | 377.1 | 472.8 | 0.0 | 193.8 | 233.8 | 33.94 | 3.164 | 3.093–3.419 | 3/3 |
| cpu-block-recent-adaptive | 26 code → 96 | 367.8 | 478.0 | 0.0 | 189.6 | 246.8 | 34.49 | 3.123 | 3.071–3.487 | 3/3 |
| cuda | 26 code → 96 | 50.8 | 86.9 | 7.8 | 8.0 | 28.1 | 125.32 | 0.809 | 0.800–0.811 | 3/3 |
| cpu | 92 copy → 48 | 909.8 | 909.8 | 51.6 | 58.7 | 61.1 | 19.09 | 3.424 | 3.372–3.432 | — |
| cpu-auto | 92 copy → 48 | 974.8 | 974.8 | 0.0 | 147.9 | 156.9 | 32.84 | 2.406 | 2.374–2.469 | 3/3 |
| cpu-budget | 92 copy → 48 | 990.2 | 990.2 | 0.0 | 215.4 | 228.0 | 31.90 | 2.441 | 2.422–2.479 | 3/3 |
| cpu-block | 92 copy → 48 | 912.3 | 912.3 | 0.0 | 207.5 | 248.5 | 32.24 | 2.430 | 2.362–2.438 | 3/3 |
| cpu-block-adaptive | 92 copy → 48 | 919.5 | 919.5 | 0.0 | 214.7 | 237.4 | 33.60 | 2.319 | 2.283–2.375 | 3/3 |
| cpu-recent | 92 copy → 48 | 933.7 | 933.7 | 0.0 | 144.1 | 167.7 | 33.43 | 2.348 | 2.307–2.363 | 3/3 |
| cpu-budget-recent | 92 copy → 48 | 960.6 | 960.6 | 0.0 | 196.4 | 245.6 | 32.31 | 2.387 | 2.338–2.440 | 3/3 |
| cpu-block-recent | 92 copy → 48 | 919.4 | 919.4 | 0.0 | 186.3 | 200.1 | 33.28 | 2.300 | 2.262–2.372 | 3/3 |
| cpu-block-recent-adaptive | 92 copy → 48 | 923.2 | 923.2 | 0.0 | 192.4 | 210.6 | 37.37 | 2.182 | 2.181–2.208 | 3/3 |
| cuda | 92 copy → 48 | 66.0 | 66.0 | 7.8 | 8.0 | 28.0 | 122.54 | 0.448 | 0.446–0.467 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-auto | 32 → 64 | 111 | 300 | 37.0% | 3/3 | -6.7% |
| cpu-auto | 26 code → 96 | 219 | 255 | 85.9% | 3/3 | +34.3% |
| cpu-auto | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +29.7% |
| cpu-budget | 32 → 64 | 99 | 219 | 45.2% | 3/3 | -25.0% |
| cpu-budget | 26 code → 96 | 237 | 270 | 87.8% | 3/3 | +31.1% |
| cpu-budget | 92 copy → 48 | 120 | 129 | 93.0% | 3/3 | +28.7% |
| cpu-block | 32 → 64 | 96 | 186 | 51.6% | 3/3 | -19.5% |
| cpu-block | 26 code → 96 | 240 | 267 | 89.9% | 3/3 | +37.7% |
| cpu-block | 92 copy → 48 | 120 | 129 | 93.0% | 3/3 | +29.0% |
| cpu-block-adaptive | 32 → 64 | 79 | 133 | 59.4% | 3/3 | -13.4% |
| cpu-block-adaptive | 26 code → 96 | 237 | 264 | 89.8% | 3/3 | +39.1% |
| cpu-block-adaptive | 92 copy → 48 | 117 | 117 | 100.0% | 3/3 | +32.3% |
| cpu-recent | 32 → 64 | 99 | 348 | 28.4% | 3/3 | -17.2% |
| cpu-recent | 26 code → 96 | 216 | 273 | 79.1% | 3/3 | +33.1% |
| cpu-recent | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +31.4% |
| cpu-budget-recent | 32 → 64 | 90 | 210 | 42.9% | 3/3 | -12.0% |
| cpu-budget-recent | 26 code → 96 | 235 | 274 | 85.8% | 3/3 | +39.3% |
| cpu-budget-recent | 92 copy → 48 | 117 | 129 | 90.7% | 3/3 | +30.3% |
| cpu-block-recent | 32 → 64 | 90 | 180 | 50.0% | 3/3 | -7.3% |
| cpu-block-recent | 26 code → 96 | 237 | 270 | 87.8% | 3/3 | +41.7% |
| cpu-block-recent | 92 copy → 48 | 117 | 126 | 92.9% | 3/3 | +32.8% |
| cpu-block-recent-adaptive | 32 → 64 | 60 | 128 | 46.9% | 3/3 | -8.9% |
| cpu-block-recent-adaptive | 26 code → 96 | 234 | 267 | 87.6% | 3/3 | +42.5% |
| cpu-block-recent-adaptive | 92 copy → 48 | 117 | 117 | 100.0% | 3/3 | +36.3% |
