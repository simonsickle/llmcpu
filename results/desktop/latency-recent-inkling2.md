# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Quad unpacks the fitted vocabulary matrix once for four verification columns. Shorter groups still use paired or individual columns.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Recent with fit, sign or quad uses the main model’s bounded search and builds the next draft list from its surviving exact scores, prompt tokens and reserved rows. The full-head control remains eligible to propose different guesses.

Block compares every possible prefix of a generated DSpark block, including keeping only the committed anchor. Its cost includes draft generation for all lengths. Adaptive can also skip an entire future block after several expensive guesses. See [the prefix policy](matrix-methods.md#choosing-after-a-complete-block).

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Hybrid-span tries a copy, edit or numeric continuation of up to 511 tokens. When that fails, the neural prediction head keeps its usual three- or four-token cap.

CPU-exact and the engines with pack in their name use the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Sign uses fitted three-bit estimates. Sign-mixed starts with the mixed estimates. Both read one additional bit per coordinate only for rows that survive the first bound. A second bound selects rows for the original dot product. These runs require greedy decoding. See [residual bound checks](screen-sign.md).

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.338 | 1.884 | 4.342 | 4.454 | Paris |
| cpu-recent | 0.564 | 2.043 | 4.479 | 4.623 | Paris |
| cpu-recent-fit | 0.582 | 2.127 | 4.610 | 4.775 | Paris |
| cpu-recent-quad | 0.588 | 2.122 | 4.627 | 4.790 | Paris |
| cpu-recent-sign | 0.575 | 2.086 | 4.670 | 4.839 | Paris |
| cpu-block-recent | 0.571 | 2.045 | 4.365 | 4.365 | Paris |
| cpu-block-recent-fit | 0.600 | 2.085 | 4.462 | 4.633 | Paris |
| cpu-pack-recent-fit | 0.585 | 32.919 | 35.601 | 35.771 | Paris |
| cpu-block-pack-fit | 0.593 | 2.385 | 4.683 | 4.873 | Paris |
| cpu-pack-hybrid-fit | 0.635 | 2.122 | 4.497 | 4.655 | Paris |
| cuda | 6.570 | 6.706 | 6.943 | 6.959 | Paris |

| Tokens in → out | cpu end s | cpu-recent end s | cpu-recent-fit end s | cpu-recent-quad end s | cpu-recent-sign end s | cpu-block-recent end s | cpu-block-recent-fit end s | cpu-pack-recent-fit end s | cpu-block-pack-fit end s | cpu-pack-hybrid-fit end s | cuda end s | cpu / cpu-recent | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.771 | 4.552 | 4.755 | 4.624 | 4.902 | 4.171 | 4.156 | 4.446 | 4.048 | 4.753 | 0.556 | 0.83× | 6.78× | 3/3 |
| 256 → 64 | 5.440 | 6.441 | 6.699 | 6.471 | 6.848 | 5.692 | 6.063 | 6.352 | 5.760 | 6.507 | 0.591 | 0.84× | 9.20× | 3/3 |
| 26 code → 96 | 5.343 | 3.581 | 4.115 | 3.972 | 4.330 | 3.261 | 3.669 | 4.017 | 3.432 | 4.019 | 0.815 | 1.49× | 6.56× | 3/3 |
| 92 copy → 48 | 3.365 | 2.335 | 2.289 | 2.303 | 2.330 | 2.270 | 2.289 | 2.391 | 2.135 | 1.647 | 0.448 | 1.44× | 7.51× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-recent trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 429.5 | 429.5 | 51.2 | 63.3 | 70.5 | 18.85 | 3.771 | 3.749–4.034 | — |
| cpu-recent | 32 → 64 | 463.4 | 463.4 | 0.0 | 151.2 | 205.4 | 15.41 | 4.552 | 4.523–4.826 | 3/3 |
| cpu-recent-fit | 32 → 64 | 425.6 | 425.6 | 0.0 | 151.9 | 185.7 | 14.84 | 4.755 | 4.623–4.835 | 3/3 |
| cpu-recent-quad | 32 → 64 | 431.4 | 431.4 | 0.0 | 147.2 | 185.9 | 15.03 | 4.624 | 4.606–4.797 | 3/3 |
| cpu-recent-sign | 32 → 64 | 430.0 | 430.0 | 123.8 | 139.8 | 191.9 | 14.08 | 4.902 | 4.857–5.154 | 3/3 |
| cpu-block-recent | 32 → 64 | 478.6 | 478.6 | 73.7 | 138.8 | 173.3 | 17.06 | 4.171 | 4.010–4.326 | 3/3 |
| cpu-block-recent-fit | 32 → 64 | 426.4 | 426.4 | 70.4 | 146.5 | 191.7 | 16.89 | 4.156 | 4.050–4.325 | 3/3 |
| cpu-pack-recent-fit | 32 → 64 | 462.1 | 462.1 | 0.0 | 137.7 | 173.3 | 15.71 | 4.446 | 4.407–4.935 | 3/3 |
| cpu-block-pack-fit | 32 → 64 | 449.9 | 449.9 | 69.1 | 140.4 | 182.5 | 17.51 | 4.048 | 3.918–4.208 | 3/3 |
| cpu-pack-hybrid-fit | 32 → 64 | 486.9 | 486.9 | 59.6 | 156.9 | 215.9 | 14.77 | 4.753 | 4.666–4.794 | 3/3 |
| cuda | 32 → 64 | 52.2 | 52.2 | 7.8 | 7.9 | 21.9 | 124.85 | 0.556 | 0.554–0.563 | 0/3 |
| cpu | 256 → 64 | 1931.0 | 1931.0 | 53.4 | 60.8 | 64.8 | 18.22 | 5.440 | 5.121–5.535 | — |
| cpu-recent | 256 → 64 | 1893.9 | 1893.9 | 119.9 | 161.7 | 187.6 | 14.06 | 6.441 | 6.255–6.517 | 3/3 |
| cpu-recent-fit | 256 → 64 | 1977.0 | 1977.0 | 127.4 | 161.2 | 202.1 | 13.08 | 6.699 | 6.680–6.853 | 3/3 |
| cpu-recent-quad | 256 → 64 | 1785.3 | 1785.3 | 125.0 | 146.4 | 198.0 | 13.43 | 6.471 | 6.406–6.621 | 3/3 |
| cpu-recent-sign | 256 → 64 | 1807.0 | 1807.0 | 126.9 | 153.6 | 224.7 | 12.50 | 6.848 | 6.680–6.981 | 3/3 |
| cpu-block-recent | 256 → 64 | 1774.6 | 1774.6 | 75.6 | 144.8 | 211.2 | 16.08 | 5.692 | 5.678–5.915 | 3/3 |
| cpu-block-recent-fit | 256 → 64 | 1929.4 | 1929.4 | 73.8 | 162.8 | 202.5 | 15.45 | 6.063 | 5.913–6.237 | 3/3 |
| cpu-pack-recent-fit | 256 → 64 | 1754.8 | 1754.8 | 123.6 | 143.9 | 212.2 | 13.68 | 6.352 | 6.311–6.549 | 3/3 |
| cpu-block-pack-fit | 256 → 64 | 1771.1 | 1771.1 | 71.4 | 147.3 | 193.6 | 15.80 | 5.760 | 5.690–5.935 | 3/3 |
| cpu-pack-hybrid-fit | 256 → 64 | 1764.1 | 1764.1 | 121.5 | 153.7 | 207.9 | 13.18 | 6.507 | 6.465–6.682 | 3/3 |
| cuda | 256 → 64 | 84.0 | 84.0 | 7.8 | 8.1 | 19.7 | 124.17 | 0.591 | 0.589–0.596 | 0/3 |
| cpu | 26 code → 96 | 404.2 | 517.8 | 51.0 | 58.1 | 63.3 | 19.26 | 5.343 | 5.291–5.344 | — |
| cpu-recent | 26 code → 96 | 410.7 | 546.1 | 0.0 | 147.0 | 159.0 | 29.97 | 3.581 | 3.575–3.620 | 3/3 |
| cpu-recent-fit | 26 code → 96 | 364.1 | 500.2 | 0.0 | 143.8 | 169.6 | 25.52 | 4.115 | 4.035–4.146 | 3/3 |
| cpu-recent-quad | 26 code → 96 | 369.2 | 539.0 | 0.0 | 136.8 | 187.3 | 26.37 | 3.972 | 3.935–4.089 | 3/3 |
| cpu-recent-sign | 26 code → 96 | 371.5 | 506.0 | 0.0 | 142.9 | 178.4 | 24.18 | 4.330 | 4.268–4.390 | 3/3 |
| cpu-block-recent | 26 code → 96 | 388.8 | 484.4 | 0.0 | 193.7 | 217.3 | 33.71 | 3.261 | 3.108–3.317 | 3/3 |
| cpu-block-recent-fit | 26 code → 96 | 358.2 | 476.8 | 0.0 | 191.7 | 232.6 | 28.98 | 3.669 | 3.559–3.724 | 3/3 |
| cpu-pack-recent-fit | 26 code → 96 | 394.7 | 544.5 | 0.0 | 139.7 | 182.4 | 26.31 | 4.017 | 3.928–4.031 | 3/3 |
| cpu-block-pack-fit | 26 code → 96 | 343.3 | 434.1 | 0.0 | 187.3 | 212.9 | 30.73 | 3.432 | 3.371–3.578 | 3/3 |
| cpu-pack-hybrid-fit | 26 code → 96 | 375.2 | 528.5 | 0.0 | 142.6 | 213.6 | 25.94 | 4.019 | 3.954–4.110 | 3/3 |
| cuda | 26 code → 96 | 60.6 | 91.1 | 7.8 | 8.0 | 28.1 | 124.83 | 0.815 | 0.811–0.834 | 3/3 |
| cpu | 92 copy → 48 | 907.4 | 907.4 | 51.3 | 58.0 | 62.1 | 19.12 | 3.365 | 3.355–3.394 | — |
| cpu-recent | 92 copy → 48 | 940.7 | 940.7 | 0.0 | 143.4 | 174.2 | 33.37 | 2.335 | 2.329–2.399 | 3/3 |
| cpu-recent-fit | 92 copy → 48 | 927.7 | 927.7 | 0.0 | 141.7 | 145.5 | 34.64 | 2.289 | 2.270–2.301 | 3/3 |
| cpu-recent-quad | 92 copy → 48 | 902.2 | 902.2 | 0.0 | 140.7 | 205.8 | 33.45 | 2.303 | 2.261–2.343 | 3/3 |
| cpu-recent-sign | 92 copy → 48 | 913.9 | 913.9 | 0.0 | 140.5 | 170.4 | 33.92 | 2.330 | 2.253–2.362 | 3/3 |
| cpu-block-recent | 92 copy → 48 | 916.5 | 916.5 | 0.0 | 185.3 | 212.2 | 34.69 | 2.270 | 2.263–2.322 | 3/3 |
| cpu-block-recent-fit | 92 copy → 48 | 916.0 | 916.0 | 0.0 | 192.9 | 217.5 | 35.08 | 2.289 | 2.227–2.307 | 3/3 |
| cpu-pack-recent-fit | 92 copy → 48 | 924.7 | 924.7 | 0.0 | 147.2 | 160.5 | 33.59 | 2.391 | 2.256–2.403 | 3/3 |
| cpu-block-pack-fit | 92 copy → 48 | 903.9 | 903.9 | 0.0 | 184.9 | 192.1 | 38.15 | 2.135 | 2.127–2.148 | 3/3 |
| cpu-pack-hybrid-fit | 92 copy → 48 | 931.9 | 931.9 | 0.0 | 141.6 | 315.1 | 64.23 | 1.647 | 1.635–1.695 | 3/3 |
| cuda | 92 copy → 48 | 67.3 | 67.3 | 7.8 | 8.0 | 23.1 | 123.19 | 0.448 | 0.445–0.469 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-recent | 32 → 64 | 99 | 348 | 28.4% | 3/3 | -20.7% |
| cpu-recent | 256 → 64 | 93 | 381 | 24.4% | 3/3 | -18.4% |
| cpu-recent | 26 code → 96 | 216 | 273 | 79.1% | 3/3 | +33.0% |
| cpu-recent | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +30.6% |
| cpu-recent-fit | 32 → 64 | 96 | 360 | 26.7% | 3/3 | -26.1% |
| cpu-recent-fit | 256 → 64 | 87 | 405 | 21.5% | 3/3 | -23.1% |
| cpu-recent-fit | 26 code → 96 | 204 | 309 | 66.0% | 3/3 | +23.0% |
| cpu-recent-fit | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +32.0% |
| cpu-recent-quad | 32 → 64 | 96 | 360 | 26.7% | 3/3 | -22.6% |
| cpu-recent-quad | 256 → 64 | 87 | 405 | 21.5% | 3/3 | -19.0% |
| cpu-recent-quad | 26 code → 96 | 204 | 309 | 66.0% | 3/3 | +25.7% |
| cpu-recent-quad | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +31.6% |
| cpu-recent-sign | 32 → 64 | 90 | 384 | 23.4% | 3/3 | -30.0% |
| cpu-recent-sign | 256 → 64 | 84 | 417 | 20.1% | 3/3 | -25.9% |
| cpu-recent-sign | 26 code → 96 | 198 | 333 | 59.5% | 3/3 | +19.0% |
| cpu-recent-sign | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +30.8% |
| cpu-block-recent | 32 → 64 | 90 | 180 | 50.0% | 3/3 | -10.6% |
| cpu-block-recent | 256 → 64 | 87 | 186 | 46.8% | 3/3 | -4.6% |
| cpu-block-recent | 26 code → 96 | 237 | 270 | 87.8% | 3/3 | +39.0% |
| cpu-block-recent | 92 copy → 48 | 117 | 126 | 92.9% | 3/3 | +32.5% |
| cpu-block-recent-fit | 32 → 64 | 87 | 186 | 46.8% | 3/3 | -10.2% |
| cpu-block-recent-fit | 256 → 64 | 81 | 198 | 40.9% | 3/3 | -11.4% |
| cpu-block-recent-fit | 26 code → 96 | 225 | 285 | 78.9% | 3/3 | +31.3% |
| cpu-block-recent-fit | 92 copy → 48 | 120 | 129 | 93.0% | 3/3 | +32.0% |
| cpu-pack-recent-fit | 32 → 64 | 96 | 360 | 26.7% | 3/3 | -17.9% |
| cpu-pack-recent-fit | 256 → 64 | 87 | 405 | 21.5% | 3/3 | -16.8% |
| cpu-pack-recent-fit | 26 code → 96 | 204 | 309 | 66.0% | 3/3 | +24.8% |
| cpu-pack-recent-fit | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +29.0% |
| cpu-block-pack-fit | 32 → 64 | 87 | 186 | 46.8% | 3/3 | -7.3% |
| cpu-block-pack-fit | 256 → 64 | 81 | 198 | 40.9% | 3/3 | -5.9% |
| cpu-block-pack-fit | 26 code → 96 | 225 | 285 | 78.9% | 3/3 | +35.8% |
| cpu-block-pack-fit | 92 copy → 48 | 120 | 129 | 93.0% | 3/3 | +36.6% |
| cpu-pack-hybrid-fit | 32 → 64 | 93 | 387 | 24.0% | 3/3 | -26.0% |
| cpu-pack-hybrid-fit | 256 → 64 | 84 | 432 | 19.4% | 3/3 | -19.6% |
| cpu-pack-hybrid-fit | 26 code → 96 | 204 | 309 | 66.0% | 3/3 | +24.8% |
| cpu-pack-hybrid-fit | 92 copy → 48 | 132 | 132 | 100.0% | 3/3 | +51.0% |
