# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Recent with fit, sign or quad uses the main model’s bounded search and builds the next draft list from its surviving exact scores, prompt tokens and reserved rows. The full-head control remains eligible to propose different guesses.

Trim compares all prefixes after generating an MTP draft. Every option pays the time already spent drafting. The main model only checks the retained prefix, which may be empty. Reported proposal counts cover tokens sent to verification.

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Hybrid-span tries a copy, edit or numeric continuation of up to 511 tokens. If no match is found, the neural head uses its own cap. Trim and block allow up to seven guesses, or fifteen for trim engines with long in their name.

Fifteen allows up to 15 sequential Qwen proposals. Budget-long can stop before that cap. The draft must earn back every extra step through accepted target tokens.

CPU-exact and the engines with pack in their name use the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All CPU variants use the same additional kernels from `--tuned-ops` with these `LLMCPU_` settings, `DELTA_PIPE=1`, `DIAGONAL=5`, `GROUPED_KV=1`, `HC_PRE=2`, `K_CHUNK=1`, `Q8_TRANSPOSE=127`, `RMS=2`, `STREAM_ROWS=5`, `TOP_K=1`.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.761 | 1.323 | 1.323 | 1.379 | Paris |
| cpu-trim-pack-span-long-fit | 0.867 | 1.892 | 1.892 | 2.091 | Paris |
| cpu-trim-pack-span-fit | 0.890 | 1.705 | 1.705 | 1.910 | Paris |
| cpu-pack-hybrid-fit | 0.931 | 1.991 | 1.991 | 2.146 | Paris |
| cpu-pack-fit | 0.977 | 1.543 | 1.543 | 1.626 | Paris |
| cuda | 6.630 | 6.756 | 6.756 | 6.772 | Paris |

| Tokens in → out | cpu end s | cpu-trim-pack-span-long-fit end s | cpu-trim-pack-span-fit end s | cpu-pack-hybrid-fit end s | cpu-pack-fit end s | cuda end s | cpu / cpu-trim-pack-span-long-fit | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 → 64 | 3.206 | 1.727 | 1.538 | 1.657 | 2.863 | 0.453 | 1.86× | 7.08× | 2/2 |
| 32 → 64 | 3.174 | 2.269 | 2.262 | 2.464 | 2.902 | 0.466 | 1.40× | 6.81× | 2/2 |
| 256 → 64 | 3.969 | 3.282 | 3.437 | 3.604 | 3.825 | 0.487 | 1.21× | 8.15× | 2/2 |
| 21 code → 96 | 4.457 | 2.034 | 2.100 | 2.322 | 4.044 | 0.678 | 2.19× | 6.57× | 2/2 |
| 88 copy → 48 | 2.592 | 0.958 | 1.054 | 0.972 | 2.332 | 0.368 | 2.71× | 7.04× | 2/2 |
| 323 edit → 112 | 6.391 | 2.278 | 2.302 | 2.395 | 5.778 | 0.805 | 2.81× | 7.94× | 2/2 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-trim-pack-span-long-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 1 → 64 | 77.0 | 77.0 | 47.1 | 59.5 | 85.8 | 20.20 | 3.206 | 3.035–3.378 | — |
| cpu-trim-pack-span-long-fit | 1 → 64 | 133.4 | 133.4 | 0.0 | 105.6 | 128.3 | 39.86 | 1.727 | 1.548–1.905 | 2/2 |
| cpu-trim-pack-span-fit | 1 → 64 | 109.2 | 109.2 | 0.0 | 117.5 | 128.6 | 44.52 | 1.538 | 1.390–1.686 | 2/2 |
| cpu-pack-hybrid-fit | 1 → 64 | 90.3 | 90.3 | 0.0 | 111.0 | 162.3 | 41.26 | 1.657 | 1.388–1.925 | 2/2 |
| cpu-pack-fit | 1 → 64 | 104.6 | 104.6 | 41.9 | 53.7 | 93.7 | 22.98 | 2.863 | 2.606–3.120 | 2/2 |
| cuda | 1 → 64 | 20.5 | 20.5 | 6.6 | 6.9 | 17.8 | 145.65 | 0.453 | 0.447–0.459 | 0/2 |
| cpu | 32 → 64 | 282.4 | 282.4 | 45.5 | 50.7 | 53.7 | 21.82 | 3.174 | 3.006–3.343 | — |
| cpu-trim-pack-span-long-fit | 32 → 64 | 347.9 | 347.9 | 0.0 | 83.5 | 139.6 | 32.94 | 2.269 | 2.088–2.449 | 2/2 |
| cpu-trim-pack-span-fit | 32 → 64 | 293.6 | 293.6 | 0.0 | 87.9 | 154.3 | 32.06 | 2.262 | 2.135–2.388 | 2/2 |
| cpu-pack-hybrid-fit | 32 → 64 | 292.4 | 292.4 | 0.0 | 89.2 | 175.5 | 29.03 | 2.464 | 2.365–2.562 | 2/2 |
| cpu-pack-fit | 32 → 64 | 295.5 | 295.5 | 40.7 | 45.9 | 49.8 | 24.22 | 2.902 | 2.726–3.077 | 2/2 |
| cuda | 32 → 64 | 34.0 | 34.0 | 6.7 | 6.8 | 18.1 | 145.97 | 0.466 | 0.461–0.471 | 0/2 |
| cpu | 256 → 64 | 1152.1 | 1152.1 | 44.0 | 49.5 | 53.0 | 22.37 | 3.969 | 3.792–4.147 | — |
| cpu-trim-pack-span-long-fit | 256 → 64 | 1215.5 | 1215.5 | 45.2 | 89.5 | 118.0 | 30.49 | 3.282 | 3.127–3.438 | 2/2 |
| cpu-trim-pack-span-fit | 256 → 64 | 1226.8 | 1226.8 | 46.8 | 99.5 | 134.8 | 28.56 | 3.437 | 3.235–3.639 | 2/2 |
| cpu-pack-hybrid-fit | 256 → 64 | 1231.2 | 1231.2 | 0.0 | 81.6 | 144.8 | 26.55 | 3.604 | 3.464–3.744 | 2/2 |
| cpu-pack-fit | 256 → 64 | 1235.9 | 1235.9 | 40.3 | 45.8 | 50.0 | 24.35 | 3.825 | 3.611–4.039 | 2/2 |
| cuda | 256 → 64 | 55.8 | 55.8 | 6.7 | 6.9 | 14.0 | 146.23 | 0.487 | 0.485–0.488 | 0/2 |
| cpu | 21 code → 96 | 187.4 | 187.4 | 44.2 | 48.7 | 61.0 | 22.26 | 4.457 | 4.347–4.568 | — |
| cpu-trim-pack-span-long-fit | 21 code → 96 | 193.2 | 193.2 | 0.0 | 106.9 | 150.3 | 51.71 | 2.034 | 1.939–2.129 | 2/2 |
| cpu-trim-pack-span-fit | 21 code → 96 | 209.3 | 209.3 | 0.0 | 98.2 | 116.1 | 50.26 | 2.100 | 2.090–2.109 | 2/2 |
| cpu-pack-hybrid-fit | 21 code → 96 | 205.4 | 205.4 | 0.0 | 79.2 | 91.6 | 44.91 | 2.322 | 2.254–2.391 | 2/2 |
| cpu-pack-fit | 21 code → 96 | 192.2 | 192.2 | 39.6 | 46.7 | 51.5 | 24.67 | 4.044 | 4.001–4.087 | 2/2 |
| cuda | 21 code → 96 | 30.6 | 30.6 | 6.7 | 6.9 | 18.6 | 146.75 | 0.678 | 0.678–0.678 | 0/2 |
| cpu | 88 copy → 48 | 521.1 | 521.1 | 43.6 | 45.1 | 53.2 | 22.70 | 2.592 | 2.542–2.642 | — |
| cpu-trim-pack-span-long-fit | 88 copy → 48 | 499.9 | 499.9 | 0.0 | 100.0 | 190.7 | 102.87 | 0.958 | 0.918–0.999 | 2/2 |
| cpu-trim-pack-span-fit | 88 copy → 48 | 542.9 | 542.9 | 0.0 | 113.8 | 203.5 | 92.64 | 1.054 | 1.033–1.075 | 2/2 |
| cpu-pack-hybrid-fit | 88 copy → 48 | 522.4 | 522.4 | 0.0 | 79.0 | 242.6 | 104.96 | 0.972 | 0.917–1.028 | 2/2 |
| cpu-pack-fit | 88 copy → 48 | 467.4 | 467.4 | 39.1 | 43.3 | 44.0 | 25.21 | 2.332 | 2.310–2.355 | 2/2 |
| cuda | 88 copy → 48 | 42.9 | 42.9 | 6.7 | 6.9 | 17.9 | 144.59 | 0.368 | 0.358–0.379 | 2/2 |
| cpu | 323 edit → 112 | 1328.6 | 1377.9 | 44.2 | 52.0 | 75.4 | 21.93 | 6.391 | 6.297–6.485 | — |
| cpu-trim-pack-span-long-fit | 323 edit → 112 | 1391.1 | 1502.8 | 0.0 | 0.0 | 481.4 | 125.88 | 2.278 | 2.234–2.322 | 2/2 |
| cpu-trim-pack-span-fit | 323 edit → 112 | 1422.1 | 1535.5 | 0.0 | 0.0 | 474.7 | 126.64 | 2.302 | 2.179–2.425 | 2/2 |
| cpu-pack-hybrid-fit | 323 edit → 112 | 1488.6 | 1570.5 | 0.0 | 0.0 | 447.2 | 122.93 | 2.395 | 2.363–2.428 | 2/2 |
| cpu-pack-fit | 323 edit → 112 | 1252.3 | 1295.5 | 39.5 | 45.9 | 95.0 | 24.53 | 5.778 | 5.747–5.810 | 2/2 |
| cuda | 323 edit → 112 | 50.9 | 64.7 | 6.7 | 7.0 | 13.8 | 147.20 | 0.805 | 0.805–0.805 | 2/2 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-trim-pack-span-long-fit | 1 → 64 | 87 | 105 | 82.9% | 2/2 | +46.1% |
| cpu-trim-pack-span-long-fit | 32 → 64 | 72 | 115 | 62.6% | 2/2 | +28.5% |
| cpu-trim-pack-span-long-fit | 256 → 64 | 61 | 113 | 54.0% | 2/2 | +17.3% |
| cpu-trim-pack-span-long-fit | 21 code → 96 | 146 | 164 | 89.0% | 2/2 | +54.4% |
| cpu-trim-pack-span-long-fit | 88 copy → 48 | 88 | 88 | 100.0% | 2/2 | +63.0% |
| cpu-trim-pack-span-long-fit | 323 edit → 112 | 216 | 216 | 100.0% | 2/2 | +64.4% |
| cpu-trim-pack-span-fit | 1 → 64 | 92 | 108 | 85.2% | 2/2 | +52.0% |
| cpu-trim-pack-span-fit | 32 → 64 | 72 | 134 | 53.7% | 2/2 | +28.8% |
| cpu-trim-pack-span-fit | 256 → 64 | 60 | 136 | 44.1% | 2/2 | +13.4% |
| cpu-trim-pack-span-fit | 21 code → 96 | 143 | 167 | 85.6% | 2/2 | +52.9% |
| cpu-trim-pack-span-fit | 88 copy → 48 | 88 | 88 | 100.0% | 2/2 | +59.3% |
| cpu-trim-pack-span-fit | 323 edit → 112 | 216 | 216 | 100.0% | 2/2 | +64.0% |
| cpu-pack-hybrid-fit | 1 → 64 | 94 | 132 | 71.2% | 2/2 | +48.3% |
| cpu-pack-hybrid-fit | 32 → 64 | 72 | 174 | 41.4% | 2/2 | +22.4% |
| cpu-pack-hybrid-fit | 256 → 64 | 64 | 202 | 31.7% | 2/2 | +9.2% |
| cpu-pack-hybrid-fit | 21 code → 96 | 132 | 174 | 75.9% | 2/2 | +47.9% |
| cpu-pack-hybrid-fit | 88 copy → 48 | 88 | 88 | 100.0% | 2/2 | +62.5% |
| cpu-pack-hybrid-fit | 323 edit → 112 | 214 | 214 | 100.0% | 2/2 | +62.5% |
