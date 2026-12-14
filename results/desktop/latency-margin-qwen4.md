# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Recent with fit, sign or quad uses the main model’s bounded search and builds the next draft list from its surviving exact scores, prompt tokens and reserved rows. The full-head control remains eligible to propose different guesses.

Trim compares all prefixes after generating an MTP draft. Every option pays the time already spent drafting. The main model only checks the retained prefix, which may be empty. Reported proposal counts cover tokens sent to verification.

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Margin times two direct steps, then pauses drafts when their cost exceeds the time saved on accepted tokens. Three consecutive target score gaps of at least two can end a pause early. The target alone still decides acceptance.

Fifteen allows up to 15 sequential Qwen proposals. Budget-long can stop before that cap. The draft must earn back every extra step through accepted target tokens.

CPU-exact and the engines with pack in their name use the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.712 | 1.353 | 1.353 | 1.414 | Paris |
| cpu-trim-recent | 0.716 | 1.712 | 1.712 | 1.872 | Paris |
| cpu-trim-recent-margin | 0.738 | 2.051 | 2.051 | 2.110 | Paris |
| cpu-trim-pack-long-fit | 0.764 | 1.875 | 1.875 | 2.073 | Paris |
| cpu-trim-pack-long-fit-margin | 0.773 | 1.609 | 1.609 | 1.698 | Paris |
| cuda | 6.561 | 6.821 | 6.821 | 6.890 | Paris |

| Tokens in → out | cpu end s | cpu-trim-recent end s | cpu-trim-recent-margin end s | cpu-trim-pack-long-fit end s | cpu-trim-pack-long-fit-margin end s | cuda end s | cpu / cpu-trim-recent | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.482 | 2.333 | 2.413 | 2.239 | 2.382 | 0.457 | 1.49× | 7.63× | 3/3 |
| 256 → 64 | 4.327 | 3.726 | 3.847 | 3.812 | 3.724 | 0.477 | 1.16× | 9.08× | 3/3 |
| 21 code → 96 | 4.889 | 2.390 | 2.483 | 2.213 | 2.269 | 0.670 | 2.05× | 7.30× | 3/3 |
| 88 copy → 48 | 2.955 | 1.319 | 1.525 | 1.186 | 1.434 | 0.362 | 2.24× | 8.16× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-trim-recent trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 283.5 | 283.5 | 48.8 | 64.4 | 86.3 | 19.70 | 3.482 | 3.383–4.124 | — |
| cpu-trim-recent | 32 → 64 | 287.6 | 287.6 | 0.0 | 98.8 | 122.0 | 30.73 | 2.333 | 2.316–2.828 | 3/3 |
| cpu-trim-recent-margin | 32 → 64 | 269.0 | 269.0 | 0.0 | 88.0 | 110.0 | 29.39 | 2.413 | 2.383–2.986 | 3/3 |
| cpu-trim-pack-long-fit | 32 → 64 | 321.4 | 321.4 | 0.0 | 84.3 | 116.9 | 32.86 | 2.239 | 2.200–2.690 | 3/3 |
| cpu-trim-pack-long-fit-margin | 32 → 64 | 271.0 | 271.0 | 0.0 | 93.4 | 149.6 | 29.84 | 2.382 | 2.322–2.841 | 3/3 |
| cuda | 32 → 64 | 27.7 | 27.7 | 6.7 | 6.8 | 14.5 | 146.94 | 0.457 | 0.455–0.518 | 0/3 |
| cpu | 256 → 64 | 1187.0 | 1187.0 | 49.1 | 55.9 | 66.5 | 20.06 | 4.327 | 4.323–4.960 | — |
| cpu-trim-recent | 256 → 64 | 1292.4 | 1292.4 | 51.4 | 98.3 | 117.3 | 25.89 | 3.726 | 3.615–4.183 | 3/3 |
| cpu-trim-recent-margin | 256 → 64 | 1308.1 | 1308.1 | 52.7 | 94.0 | 123.3 | 24.82 | 3.847 | 3.700–4.124 | 3/3 |
| cpu-trim-pack-long-fit | 256 → 64 | 1503.8 | 1503.8 | 48.2 | 100.8 | 125.7 | 27.30 | 3.812 | 3.486–3.944 | 3/3 |
| cpu-trim-pack-long-fit-margin | 256 → 64 | 1267.4 | 1267.4 | 46.2 | 87.0 | 132.6 | 25.64 | 3.724 | 3.672–4.102 | 3/3 |
| cuda | 256 → 64 | 46.4 | 46.4 | 6.7 | 6.9 | 13.8 | 146.52 | 0.477 | 0.476–0.500 | 0/3 |
| cpu | 21 code → 96 | 203.9 | 203.9 | 49.0 | 54.6 | 63.5 | 20.28 | 4.889 | 4.824–5.085 | — |
| cpu-trim-recent | 21 code → 96 | 193.6 | 193.6 | 0.0 | 117.4 | 151.0 | 43.85 | 2.390 | 2.310–2.434 | 3/3 |
| cpu-trim-recent-margin | 21 code → 96 | 246.2 | 246.2 | 0.0 | 114.4 | 141.6 | 42.47 | 2.483 | 2.323–2.496 | 3/3 |
| cpu-trim-pack-long-fit | 21 code → 96 | 193.7 | 193.7 | 0.0 | 120.3 | 162.2 | 47.00 | 2.213 | 2.206–2.302 | 3/3 |
| cpu-trim-pack-long-fit-margin | 21 code → 96 | 225.5 | 225.5 | 0.0 | 104.0 | 150.9 | 46.90 | 2.269 | 2.196–2.410 | 3/3 |
| cuda | 21 code → 96 | 24.4 | 24.4 | 6.7 | 6.9 | 18.0 | 147.18 | 0.670 | 0.666–0.673 | 0/3 |
| cpu | 88 copy → 48 | 561.5 | 561.5 | 45.4 | 54.3 | 281.1 | 19.12 | 2.955 | 2.910–7.778 | — |
| cpu-trim-recent | 88 copy → 48 | 565.1 | 565.1 | 0.0 | 121.2 | 141.1 | 62.88 | 1.319 | 1.272–1.345 | 3/3 |
| cpu-trim-recent-margin | 88 copy → 48 | 577.6 | 577.6 | 0.0 | 115.1 | 125.1 | 48.67 | 1.525 | 1.513–1.605 | 3/3 |
| cpu-trim-pack-long-fit | 88 copy → 48 | 534.5 | 534.5 | 0.0 | 158.2 | 185.0 | 73.42 | 1.186 | 1.163–1.197 | 3/3 |
| cpu-trim-pack-long-fit-margin | 88 copy → 48 | 541.8 | 541.8 | 0.0 | 112.3 | 121.6 | 52.67 | 1.434 | 1.419–1.455 | 3/3 |
| cuda | 88 copy → 48 | 41.7 | 41.7 | 6.7 | 6.9 | 13.7 | 146.64 | 0.362 | 0.356–0.388 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-trim-recent | 32 → 64 | 108 | 172 | 62.8% | 3/3 | +33.0% |
| cpu-trim-recent | 256 → 64 | 90 | 166 | 54.2% | 3/3 | +13.9% |
| cpu-trim-recent | 21 code → 96 | 215 | 244 | 88.1% | 3/3 | +51.1% |
| cpu-trim-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +55.4% |
| cpu-trim-recent-margin | 32 → 64 | 102 | 165 | 61.8% | 3/3 | +30.7% |
| cpu-trim-recent-margin | 256 → 64 | 85 | 167 | 50.9% | 3/3 | +11.1% |
| cpu-trim-recent-margin | 21 code → 96 | 213 | 243 | 87.7% | 3/3 | +49.2% |
| cpu-trim-recent-margin | 88 copy → 48 | 111 | 114 | 97.4% | 3/3 | +48.4% |
| cpu-trim-pack-long-fit | 32 → 64 | 108 | 171 | 63.2% | 3/3 | +35.7% |
| cpu-trim-pack-long-fit | 256 → 64 | 90 | 168 | 53.6% | 3/3 | +11.9% |
| cpu-trim-pack-long-fit | 21 code → 96 | 218 | 247 | 88.3% | 3/3 | +54.7% |
| cpu-trim-pack-long-fit | 88 copy → 48 | 129 | 129 | 100.0% | 3/3 | +59.9% |
| cpu-trim-pack-long-fit-margin | 32 → 64 | 102 | 165 | 61.8% | 3/3 | +31.6% |
| cpu-trim-pack-long-fit-margin | 256 → 64 | 79 | 157 | 50.3% | 3/3 | +13.9% |
| cpu-trim-pack-long-fit-margin | 21 code → 96 | 216 | 249 | 86.7% | 3/3 | +53.6% |
| cpu-trim-pack-long-fit-margin | 88 copy → 48 | 111 | 114 | 97.4% | 3/3 | +51.5% |
