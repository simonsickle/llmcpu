# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Recent with fit, sign or quad uses the main model’s bounded search and builds the next draft list from its surviving exact scores, prompt tokens and reserved rows. The full-head control remains eligible to propose different guesses.

Block compares every possible prefix of a generated DSpark block, including keeping only the committed anchor. Its cost includes draft generation for all lengths. Adaptive can also skip an entire future block after several expensive guesses. See [the prefix policy](matrix-methods.md#choosing-after-a-complete-block).

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Margin times two direct steps, then pauses drafts when their cost exceeds the time saved on accepted tokens. Three consecutive target score gaps of at least two can end a pause early. The target alone still decides acceptance.

CPU-exact and the engines with pack in their name use the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.338 | 1.807 | 4.251 | 4.363 | Paris |
| cpu-block-recent | 0.577 | 2.044 | 4.352 | 4.352 | Paris |
| cpu-block-recent-adaptive | 0.584 | 2.223 | 4.625 | 4.777 | Paris |
| cpu-block-recent-margin | 0.537 | 1.999 | 4.392 | 4.546 | Paris |
| cpu-block-pack-fit | 0.611 | 1.949 | 4.305 | 4.472 | Paris |
| cpu-block-pack-fit-margin | 0.578 | 2.066 | 4.346 | 4.507 | Paris |
| cuda | 5.755 | 5.876 | 6.111 | 6.127 | Paris |

| Tokens in → out | cpu end s | cpu-block-recent end s | cpu-block-recent-adaptive end s | cpu-block-recent-margin end s | cpu-block-pack-fit end s | cpu-block-pack-fit-margin end s | cuda end s | cpu / cpu-block-recent | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.836 | 4.041 | 4.186 | 4.188 | 3.920 | 3.923 | 0.551 | 0.95× | 6.97× | 3/3 |
| 256 → 64 | 5.432 | 5.957 | 5.821 | 5.728 | 5.896 | 5.376 | 0.589 | 0.91× | 9.22× | 3/3 |
| 26 code → 96 | 5.301 | 3.248 | 3.253 | 3.237 | 3.479 | 3.619 | 0.796 | 1.63× | 6.66× | 3/3 |
| 92 copy → 48 | 3.379 | 2.584 | 2.225 | 2.231 | 2.135 | 2.189 | 0.441 | 1.31× | 7.67× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-block-recent trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 468.8 | 468.8 | 51.8 | 60.8 | 68.3 | 18.71 | 3.836 | 3.739–4.110 | — |
| cpu-block-recent | 32 → 64 | 434.0 | 434.0 | 73.6 | 132.1 | 174.7 | 17.35 | 4.041 | 4.017–4.274 | 3/3 |
| cpu-block-recent-adaptive | 32 → 64 | 435.4 | 435.4 | 54.1 | 130.8 | 175.9 | 16.73 | 4.186 | 4.176–4.487 | 3/3 |
| cpu-block-recent-margin | 32 → 64 | 431.0 | 431.0 | 53.5 | 122.9 | 186.1 | 17.53 | 4.188 | 3.979–4.274 | 3/3 |
| cpu-block-pack-fit | 32 → 64 | 415.8 | 415.8 | 68.6 | 127.6 | 194.0 | 17.93 | 3.920 | 3.914–4.235 | 3/3 |
| cpu-block-pack-fit-margin | 32 → 64 | 409.7 | 409.7 | 50.7 | 124.1 | 186.0 | 18.34 | 3.923 | 3.846–3.947 | 3/3 |
| cuda | 32 → 64 | 53.4 | 53.4 | 7.7 | 7.9 | 19.4 | 126.72 | 0.551 | 0.550–0.565 | 0/3 |
| cpu | 256 → 64 | 2031.0 | 2031.0 | 53.1 | 68.2 | 75.0 | 18.19 | 5.432 | 5.172–5.968 | — |
| cpu-block-recent | 256 → 64 | 1995.1 | 1995.1 | 76.2 | 150.8 | 214.3 | 15.71 | 5.957 | 5.845–6.817 | 3/3 |
| cpu-block-recent-adaptive | 256 → 64 | 1999.3 | 1999.3 | 59.4 | 139.4 | 208.7 | 16.48 | 5.821 | 5.817–5.997 | 3/3 |
| cpu-block-recent-margin | 256 → 64 | 1871.3 | 1871.3 | 56.7 | 154.4 | 196.1 | 16.33 | 5.728 | 5.567–5.847 | 3/3 |
| cpu-block-pack-fit | 256 → 64 | 1882.8 | 1882.8 | 71.5 | 148.3 | 237.1 | 15.70 | 5.896 | 5.811–6.085 | 3/3 |
| cpu-block-pack-fit-margin | 256 → 64 | 1765.9 | 1765.9 | 51.1 | 148.6 | 194.1 | 17.58 | 5.376 | 5.350–5.412 | 3/3 |
| cuda | 256 → 64 | 83.0 | 83.0 | 7.8 | 8.0 | 19.6 | 124.46 | 0.589 | 0.585–0.599 | 0/3 |
| cpu | 26 code → 96 | 370.6 | 479.2 | 51.0 | 57.6 | 62.9 | 19.27 | 5.301 | 5.283–5.357 | — |
| cpu-block-recent | 26 code → 96 | 387.7 | 489.4 | 0.0 | 189.3 | 258.2 | 33.22 | 3.248 | 3.168–3.466 | 3/3 |
| cpu-block-recent-adaptive | 26 code → 96 | 408.0 | 519.1 | 0.0 | 194.1 | 257.5 | 33.39 | 3.253 | 3.108–3.388 | 3/3 |
| cpu-block-recent-margin | 26 code → 96 | 355.7 | 474.0 | 0.0 | 194.9 | 254.7 | 33.42 | 3.237 | 3.119–3.587 | 3/3 |
| cpu-block-pack-fit | 26 code → 96 | 356.7 | 446.8 | 0.0 | 182.8 | 201.1 | 31.22 | 3.479 | 3.350–3.586 | 3/3 |
| cpu-block-pack-fit-margin | 26 code → 96 | 358.7 | 465.4 | 0.0 | 190.8 | 207.6 | 29.42 | 3.619 | 3.514–3.815 | 3/3 |
| cuda | 26 code → 96 | 49.5 | 77.3 | 7.7 | 7.9 | 19.3 | 127.23 | 0.796 | 0.795–0.797 | 3/3 |
| cpu | 92 copy → 48 | 895.1 | 895.1 | 51.4 | 56.9 | 67.1 | 19.13 | 3.379 | 3.345–3.428 | — |
| cpu-block-recent | 92 copy → 48 | 933.2 | 933.2 | 0.0 | 214.4 | 265.7 | 29.90 | 2.584 | 2.263–2.602 | 3/3 |
| cpu-block-recent-adaptive | 92 copy → 48 | 913.1 | 913.1 | 0.0 | 190.0 | 231.0 | 35.83 | 2.225 | 2.115–2.238 | 3/3 |
| cpu-block-recent-margin | 92 copy → 48 | 908.7 | 908.7 | 0.0 | 192.4 | 228.0 | 35.55 | 2.231 | 2.161–2.326 | 3/3 |
| cpu-block-pack-fit | 92 copy → 48 | 908.8 | 908.8 | 0.0 | 182.3 | 192.1 | 38.11 | 2.135 | 2.134–2.142 | 3/3 |
| cpu-block-pack-fit-margin | 92 copy → 48 | 905.4 | 905.4 | 0.0 | 186.7 | 211.4 | 37.68 | 2.189 | 2.117–2.354 | 3/3 |
| cuda | 92 copy → 48 | 65.6 | 65.6 | 7.7 | 7.9 | 19.7 | 125.30 | 0.441 | 0.440–0.442 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-block-recent | 32 → 64 | 90 | 180 | 50.0% | 3/3 | -5.3% |
| cpu-block-recent | 256 → 64 | 87 | 186 | 46.8% | 3/3 | -9.7% |
| cpu-block-recent | 26 code → 96 | 237 | 270 | 87.8% | 3/3 | +38.7% |
| cpu-block-recent | 92 copy → 48 | 117 | 126 | 92.9% | 3/3 | +23.5% |
| cpu-block-recent-adaptive | 32 → 64 | 58 | 130 | 44.6% | 3/3 | -9.1% |
| cpu-block-recent-adaptive | 256 → 64 | 75 | 148 | 50.7% | 3/3 | -7.2% |
| cpu-block-recent-adaptive | 26 code → 96 | 234 | 267 | 87.6% | 3/3 | +38.6% |
| cpu-block-recent-adaptive | 92 copy → 48 | 117 | 117 | 100.0% | 3/3 | +34.1% |
| cpu-block-recent-margin | 32 → 64 | 38 | 77 | 49.4% | 3/3 | -9.2% |
| cpu-block-recent-margin | 256 → 64 | 44 | 104 | 42.3% | 3/3 | -5.5% |
| cpu-block-recent-margin | 26 code → 96 | 234 | 267 | 87.6% | 3/3 | +38.9% |
| cpu-block-recent-margin | 92 copy → 48 | 117 | 117 | 100.0% | 3/3 | +34.0% |
| cpu-block-pack-fit | 32 → 64 | 87 | 186 | 46.8% | 3/3 | -2.2% |
| cpu-block-pack-fit | 256 → 64 | 81 | 198 | 40.9% | 3/3 | -8.5% |
| cpu-block-pack-fit | 26 code → 96 | 225 | 285 | 78.9% | 3/3 | +34.4% |
| cpu-block-pack-fit | 92 copy → 48 | 120 | 129 | 93.0% | 3/3 | +36.8% |
| cpu-block-pack-fit-margin | 32 → 64 | 56 | 113 | 49.6% | 3/3 | -2.2% |
| cpu-block-pack-fit-margin | 256 → 64 | 38 | 93 | 40.9% | 3/3 | +1.0% |
| cpu-block-pack-fit-margin | 26 code → 96 | 216 | 285 | 75.8% | 3/3 | +31.7% |
| cpu-block-pack-fit-margin | 92 copy → 48 | 117 | 120 | 97.5% | 3/3 | +35.2% |
