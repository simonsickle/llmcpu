# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Quad unpacks the fitted vocabulary matrix once for four verification columns. Shorter groups still use paired or individual columns.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Recent with fit, sign or quad uses the main model’s bounded search and builds the next draft list from its surviving exact scores, prompt tokens and reserved rows. The full-head control remains eligible to propose different guesses.

Trim compares all prefixes after generating an MTP draft. Every option pays the time already spent drafting. The main model only checks the retained prefix, which may be empty. Reported proposal counts cover tokens sent to verification.

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Hybrid-span tries a copy, edit or numeric continuation of up to 511 tokens. When that fails, the neural prediction head keeps its usual three- or four-token cap.

Fifteen allows up to 15 sequential Qwen proposals. Budget-long can stop before that cap. The draft must earn back every extra step through accepted target tokens.

CPU-exact and the engines with pack in their name use the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Sign uses fitted three-bit estimates. Sign-mixed starts with the mixed estimates. Both read one additional bit per coordinate only for rows that survive the first bound. A second bound selects rows for the original dot product. These runs require greedy decoding. See [residual bound checks](screen-sign.md).

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.708 | 1.309 | 1.309 | 1.373 | Paris |
| cpu-recent | 0.675 | 1.818 | 1.818 | 1.942 | Paris |
| cpu-recent-fit | 0.737 | 1.578 | 1.578 | 1.742 | Paris |
| cpu-recent-quad | 0.738 | 1.624 | 1.624 | 1.807 | Paris |
| cpu-recent-sign | 0.704 | 1.639 | 1.639 | 1.861 | Paris |
| cpu-trim-recent | 0.727 | 1.613 | 1.613 | 1.856 | Paris |
| cpu-trim-recent-fit | 0.700 | 1.672 | 1.672 | 1.887 | Paris |
| cpu-pack-recent-fit | 0.809 | 1.800 | 1.800 | 1.963 | Paris |
| cpu-trim-pack-long-fit | 0.787 | 1.576 | 1.576 | 1.778 | Paris |
| cpu-pack-hybrid-fit | 0.787 | 1.770 | 1.770 | 1.928 | Paris |
| cuda | 8.398 | 8.711 | 8.711 | 8.734 | Paris |

| Tokens in → out | cpu end s | cpu-recent end s | cpu-recent-fit end s | cpu-recent-quad end s | cpu-recent-sign end s | cpu-trim-recent end s | cpu-trim-recent-fit end s | cpu-pack-recent-fit end s | cpu-trim-pack-long-fit end s | cpu-pack-hybrid-fit end s | cuda end s | cpu / cpu-recent | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.190 | 2.416 | 2.490 | 2.338 | 2.614 | 2.352 | 2.244 | 2.484 | 2.303 | 2.488 | 0.470 | 1.32× | 6.79× | 3/3 |
| 256 → 64 | 4.201 | 3.888 | 3.819 | 3.842 | 3.864 | 3.644 | 3.654 | 4.110 | 3.675 | 3.833 | 0.478 | 1.08× | 8.79× | 3/3 |
| 21 code → 96 | 4.614 | 2.566 | 2.607 | 2.452 | 2.565 | 2.373 | 2.329 | 2.484 | 2.163 | 2.602 | 0.678 | 1.80× | 6.81× | 3/3 |
| 88 copy → 48 | 2.667 | 1.635 | 1.523 | 1.532 | 1.490 | 1.271 | 1.268 | 1.503 | 1.176 | 1.016 | 0.365 | 1.63× | 7.30× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-recent trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 259.2 | 259.2 | 45.3 | 56.2 | 64.9 | 21.50 | 3.190 | 3.162–3.817 | — |
| cpu-recent | 32 → 64 | 313.6 | 313.6 | 0.0 | 92.6 | 145.7 | 29.45 | 2.416 | 2.398–3.024 | 3/3 |
| cpu-recent-fit | 32 → 64 | 274.7 | 274.7 | 0.0 | 87.9 | 141.6 | 28.44 | 2.490 | 2.426–2.850 | 3/3 |
| cpu-recent-quad | 32 → 64 | 271.3 | 271.3 | 0.0 | 81.5 | 131.9 | 30.20 | 2.338 | 2.284–2.775 | 3/3 |
| cpu-recent-sign | 32 → 64 | 255.1 | 255.1 | 0.0 | 89.3 | 109.9 | 26.50 | 2.614 | 2.561–3.028 | 3/3 |
| cpu-trim-recent | 32 → 64 | 245.8 | 245.8 | 0.0 | 95.6 | 133.3 | 29.92 | 2.352 | 2.342–2.766 | 3/3 |
| cpu-trim-recent-fit | 32 → 64 | 247.9 | 247.9 | 0.0 | 97.4 | 127.3 | 31.53 | 2.244 | 2.228–2.834 | 3/3 |
| cpu-pack-recent-fit | 32 → 64 | 250.5 | 250.5 | 0.0 | 83.8 | 163.0 | 28.17 | 2.484 | 2.348–3.047 | 3/3 |
| cpu-trim-pack-long-fit | 32 → 64 | 254.3 | 254.3 | 0.0 | 96.6 | 146.0 | 30.69 | 2.303 | 2.252–2.704 | 3/3 |
| cpu-pack-hybrid-fit | 32 → 64 | 254.7 | 254.7 | 0.0 | 84.9 | 188.8 | 28.21 | 2.488 | 2.438–3.027 | 3/3 |
| cuda | 32 → 64 | 30.6 | 30.6 | 6.6 | 6.9 | 17.1 | 145.36 | 0.470 | 0.461–0.482 | 0/3 |
| cpu | 256 → 64 | 1164.7 | 1164.7 | 46.0 | 51.9 | 53.0 | 21.24 | 4.201 | 4.062–4.470 | — |
| cpu-recent | 256 → 64 | 1336.5 | 1336.5 | 0.0 | 87.6 | 117.4 | 24.69 | 3.888 | 3.789–4.261 | 3/3 |
| cpu-recent-fit | 256 → 64 | 1221.0 | 1221.0 | 0.0 | 85.5 | 166.0 | 24.25 | 3.819 | 3.748–4.172 | 3/3 |
| cpu-recent-quad | 256 → 64 | 1276.4 | 1276.4 | 0.1 | 86.9 | 146.7 | 25.47 | 3.842 | 3.645–4.074 | 3/3 |
| cpu-recent-sign | 256 → 64 | 1292.4 | 1292.4 | 59.9 | 92.3 | 147.8 | 23.82 | 3.864 | 3.797–4.349 | 3/3 |
| cpu-trim-recent | 256 → 64 | 1223.6 | 1223.6 | 51.8 | 100.9 | 147.0 | 26.04 | 3.644 | 3.623–3.980 | 3/3 |
| cpu-trim-recent-fit | 256 → 64 | 1241.7 | 1241.7 | 48.9 | 104.1 | 124.3 | 26.68 | 3.654 | 3.517–4.080 | 3/3 |
| cpu-pack-recent-fit | 256 → 64 | 1327.1 | 1327.1 | 0.0 | 94.1 | 110.1 | 23.95 | 4.110 | 3.910–4.207 | 3/3 |
| cpu-trim-pack-long-fit | 256 → 64 | 1386.8 | 1386.8 | 47.1 | 104.5 | 145.1 | 27.49 | 3.675 | 3.498–4.066 | 3/3 |
| cpu-pack-hybrid-fit | 256 → 64 | 1235.2 | 1235.2 | 0.0 | 88.1 | 142.4 | 24.05 | 3.833 | 3.769–4.240 | 3/3 |
| cuda | 256 → 64 | 46.8 | 46.8 | 6.7 | 6.9 | 14.0 | 146.07 | 0.478 | 0.478–0.491 | 0/3 |
| cpu | 21 code → 96 | 169.2 | 169.2 | 45.2 | 52.3 | 57.9 | 21.37 | 4.614 | 4.531–4.793 | — |
| cpu-recent | 21 code → 96 | 204.5 | 204.5 | 0.0 | 83.6 | 109.5 | 40.11 | 2.566 | 2.562–2.688 | 3/3 |
| cpu-recent-fit | 21 code → 96 | 224.4 | 224.4 | 0.0 | 88.7 | 137.4 | 39.87 | 2.607 | 2.468–2.767 | 3/3 |
| cpu-recent-quad | 21 code → 96 | 209.6 | 209.6 | 0.0 | 85.6 | 115.8 | 41.82 | 2.452 | 2.417–2.607 | 3/3 |
| cpu-recent-sign | 21 code → 96 | 208.5 | 208.5 | 0.0 | 83.8 | 169.4 | 40.21 | 2.565 | 2.540–2.652 | 3/3 |
| cpu-trim-recent | 21 code → 96 | 184.7 | 184.7 | 0.0 | 116.0 | 186.5 | 43.37 | 2.373 | 2.371–2.576 | 3/3 |
| cpu-trim-recent-fit | 21 code → 96 | 212.1 | 212.1 | 0.0 | 114.0 | 146.7 | 44.88 | 2.329 | 2.244–2.454 | 3/3 |
| cpu-pack-recent-fit | 21 code → 96 | 195.4 | 195.4 | 0.0 | 81.5 | 109.9 | 41.51 | 2.484 | 2.474–2.622 | 3/3 |
| cpu-trim-pack-long-fit | 21 code → 96 | 185.5 | 185.5 | 0.0 | 110.0 | 161.9 | 47.98 | 2.163 | 2.154–2.386 | 3/3 |
| cpu-pack-hybrid-fit | 21 code → 96 | 193.6 | 193.6 | 0.0 | 87.2 | 156.9 | 39.42 | 2.602 | 2.571–2.726 | 3/3 |
| cuda | 21 code → 96 | 31.5 | 31.5 | 6.7 | 6.8 | 14.1 | 147.72 | 0.678 | 0.668–0.688 | 0/3 |
| cpu | 88 copy → 48 | 519.5 | 519.5 | 45.0 | 50.1 | 52.5 | 21.89 | 2.667 | 2.649–2.805 | — |
| cpu-recent | 88 copy → 48 | 576.1 | 576.1 | 0.0 | 91.4 | 129.3 | 44.40 | 1.635 | 1.578–1.675 | 3/3 |
| cpu-recent-fit | 88 copy → 48 | 539.3 | 539.3 | 0.0 | 80.6 | 98.7 | 47.81 | 1.523 | 1.518–1.556 | 3/3 |
| cpu-recent-quad | 88 copy → 48 | 556.9 | 556.9 | 0.0 | 76.8 | 98.5 | 49.01 | 1.532 | 1.434–1.576 | 3/3 |
| cpu-recent-sign | 88 copy → 48 | 548.1 | 548.1 | 0.0 | 79.0 | 119.3 | 48.56 | 1.490 | 1.488–1.593 | 3/3 |
| cpu-trim-recent | 88 copy → 48 | 558.8 | 558.8 | 0.0 | 119.7 | 123.5 | 66.00 | 1.271 | 1.251–1.343 | 3/3 |
| cpu-trim-recent-fit | 88 copy → 48 | 524.6 | 524.6 | 0.0 | 120.0 | 124.5 | 65.16 | 1.268 | 1.225–1.315 | 3/3 |
| cpu-pack-recent-fit | 88 copy → 48 | 535.2 | 535.2 | 0.0 | 79.7 | 83.1 | 49.84 | 1.503 | 1.460–1.506 | 3/3 |
| cpu-trim-pack-long-fit | 88 copy → 48 | 578.4 | 578.4 | 0.0 | 121.7 | 187.5 | 78.39 | 1.176 | 1.125–1.203 | 3/3 |
| cpu-pack-hybrid-fit | 88 copy → 48 | 541.2 | 541.2 | 0.0 | 89.3 | 245.2 | 98.78 | 1.016 | 0.996–1.179 | 3/3 |
| cuda | 88 copy → 48 | 44.7 | 44.7 | 6.7 | 6.9 | 14.3 | 146.41 | 0.365 | 0.360–0.376 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-recent | 32 → 64 | 111 | 225 | 49.3% | 3/3 | +24.3% |
| cpu-recent | 256 → 64 | 96 | 276 | 34.8% | 3/3 | +7.4% |
| cpu-recent | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +44.4% |
| cpu-recent | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +38.7% |
| cpu-recent-fit | 32 → 64 | 108 | 234 | 46.2% | 3/3 | +21.9% |
| cpu-recent-fit | 256 → 64 | 96 | 276 | 34.8% | 3/3 | +9.1% |
| cpu-recent-fit | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +43.5% |
| cpu-recent-fit | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +42.9% |
| cpu-recent-quad | 32 → 64 | 108 | 234 | 46.2% | 3/3 | +26.7% |
| cpu-recent-quad | 256 → 64 | 96 | 276 | 34.8% | 3/3 | +8.6% |
| cpu-recent-quad | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +46.9% |
| cpu-recent-quad | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +42.5% |
| cpu-recent-sign | 32 → 64 | 99 | 261 | 37.9% | 3/3 | +18.0% |
| cpu-recent-sign | 256 → 64 | 93 | 279 | 33.3% | 3/3 | +8.0% |
| cpu-recent-sign | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +44.4% |
| cpu-recent-sign | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +44.1% |
| cpu-trim-recent | 32 → 64 | 108 | 172 | 62.8% | 3/3 | +26.3% |
| cpu-trim-recent | 256 → 64 | 92 | 168 | 54.8% | 3/3 | +13.3% |
| cpu-trim-recent | 21 code → 96 | 214 | 245 | 87.3% | 3/3 | +48.6% |
| cpu-trim-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +52.3% |
| cpu-trim-recent-fit | 32 → 64 | 108 | 171 | 63.2% | 3/3 | +29.7% |
| cpu-trim-recent-fit | 256 → 64 | 89 | 168 | 53.0% | 3/3 | +13.0% |
| cpu-trim-recent-fit | 21 code → 96 | 216 | 250 | 86.4% | 3/3 | +49.5% |
| cpu-trim-recent-fit | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +52.5% |
| cpu-pack-recent-fit | 32 → 64 | 108 | 234 | 46.2% | 3/3 | +22.1% |
| cpu-pack-recent-fit | 256 → 64 | 96 | 276 | 34.8% | 3/3 | +2.2% |
| cpu-pack-recent-fit | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +46.2% |
| cpu-pack-recent-fit | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +43.6% |
| cpu-trim-pack-long-fit | 32 → 64 | 108 | 172 | 62.8% | 3/3 | +27.8% |
| cpu-trim-pack-long-fit | 256 → 64 | 91 | 169 | 53.8% | 3/3 | +12.5% |
| cpu-trim-pack-long-fit | 21 code → 96 | 217 | 248 | 87.5% | 3/3 | +53.1% |
| cpu-trim-pack-long-fit | 88 copy → 48 | 129 | 129 | 100.0% | 3/3 | +55.9% |
| cpu-pack-hybrid-fit | 32 → 64 | 108 | 261 | 41.4% | 3/3 | +22.0% |
| cpu-pack-hybrid-fit | 256 → 64 | 96 | 303 | 31.7% | 3/3 | +8.8% |
| cpu-pack-hybrid-fit | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +43.6% |
| cpu-pack-hybrid-fit | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +61.9% |
