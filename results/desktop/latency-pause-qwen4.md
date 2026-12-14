# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Recent with fit, sign or quad uses the main model’s bounded search and builds the next draft list from its surviving exact scores, prompt tokens and reserved rows. The full-head control remains eligible to propose different guesses.

Trim compares all prefixes after generating an MTP draft. Every option pays the time already spent drafting. The main model only checks the retained prefix, which may be empty. Reported proposal counts cover tokens sent to verification.

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Margin times two direct steps, then pauses drafts when their cost exceeds the time saved on accepted tokens. Three consecutive target score gaps of at least two can end a pause early. The target alone still decides acceptance.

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
| cpu-pack-fit | 0.982 | 1.585 | 1.585 | 1.758 | Paris |
| cpu-trim-pack-span-long-fit | 0.960 | 1.873 | 1.873 | 2.084 | Paris |
| cpu-trim-pack-span-long-fit-margin | 0.914 | 1.908 | 1.908 | 1.999 | Paris |

| Tokens in → out | cpu-pack-fit end s | cpu-trim-pack-span-long-fit end s | cpu-trim-pack-span-long-fit-margin end s | cpu-pack-fit / cpu-trim-pack-span-long-fit | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 64 | 2.795 | 2.128 | 2.175 | 1.31× | 3/3 |
| 256 → 64 | 3.871 | 3.372 | 3.469 | 1.15× | 3/3 |
| 21 code → 96 | 3.988 | 1.959 | 2.034 | 2.04× | 3/3 |
| 88 copy → 48 | 2.379 | 0.933 | 1.065 | 2.55× | 3/3 |
| 323 edit → 112 | 5.689 | 2.171 | 2.226 | 2.62× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-pack-fit and cpu-trim-pack-span-long-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-pack-fit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-pack-fit | 32 → 64 | 225.6 | 225.6 | 39.2 | 45.1 | 77.7 | 24.40 | 2.795 | 2.778–3.290 | — |
| cpu-trim-pack-span-long-fit | 32 → 64 | 268.5 | 268.5 | 0.0 | 86.6 | 117.0 | 33.88 | 2.128 | 2.031–2.485 | 3/3 |
| cpu-trim-pack-span-long-fit-margin | 32 → 64 | 237.3 | 237.3 | 0.0 | 77.1 | 115.1 | 32.52 | 2.175 | 2.071–2.593 | 3/3 |
| cpu-pack-fit | 256 → 64 | 1222.9 | 1222.9 | 40.6 | 48.3 | 55.9 | 23.79 | 3.871 | 3.520–4.041 | — |
| cpu-trim-pack-span-long-fit | 256 → 64 | 1249.6 | 1249.6 | 46.3 | 88.7 | 101.3 | 29.69 | 3.372 | 3.099–3.621 | 3/3 |
| cpu-trim-pack-span-long-fit-margin | 256 → 64 | 1218.3 | 1218.3 | 45.5 | 81.4 | 125.7 | 28.00 | 3.469 | 3.288–3.775 | 3/3 |
| cpu-pack-fit | 21 code → 96 | 229.3 | 229.3 | 39.0 | 44.7 | 47.3 | 25.24 | 3.988 | 3.936–4.545 | — |
| cpu-trim-pack-span-long-fit | 21 code → 96 | 182.6 | 182.6 | 0.0 | 100.2 | 135.8 | 53.25 | 1.959 | 1.948–2.236 | 3/3 |
| cpu-trim-pack-span-long-fit-margin | 21 code → 96 | 192.5 | 192.5 | 0.0 | 93.3 | 144.7 | 51.27 | 2.034 | 1.997–2.280 | 3/3 |
| cpu-pack-fit | 88 copy → 48 | 482.2 | 482.2 | 39.7 | 46.2 | 50.4 | 24.61 | 2.379 | 2.371–2.519 | — |
| cpu-trim-pack-span-long-fit | 88 copy → 48 | 493.8 | 493.8 | 0.0 | 99.6 | 194.2 | 104.30 | 0.933 | 0.928–1.053 | 3/3 |
| cpu-trim-pack-span-long-fit-margin | 88 copy → 48 | 491.8 | 491.8 | 0.0 | 105.2 | 200.1 | 81.38 | 1.065 | 1.062–1.166 | 3/3 |
| cpu-pack-fit | 323 edit → 112 | 1230.8 | 1272.9 | 39.4 | 44.4 | 51.4 | 24.90 | 5.689 | 5.627–5.770 | — |
| cpu-trim-pack-span-long-fit | 323 edit → 112 | 1355.8 | 1462.3 | 0.0 | 0.0 | 445.1 | 135.69 | 2.171 | 2.137–2.377 | 3/3 |
| cpu-trim-pack-span-long-fit-margin | 323 edit → 112 | 1320.3 | 1367.5 | 0.0 | 0.0 | 410.3 | 120.73 | 2.226 | 2.216–2.452 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu-pack-fit | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-trim-pack-span-long-fit | 32 → 64 | 108 | 171 | 63.2% | 3/3 | +23.8% |
| cpu-trim-pack-span-long-fit | 256 → 64 | 90 | 168 | 53.6% | 3/3 | +12.9% |
| cpu-trim-pack-span-long-fit | 21 code → 96 | 219 | 246 | 89.0% | 3/3 | +50.9% |
| cpu-trim-pack-span-long-fit | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +60.8% |
| cpu-trim-pack-span-long-fit | 323 edit → 112 | 324 | 324 | 100.0% | 3/3 | +61.8% |
| cpu-trim-pack-span-long-fit-margin | 32 → 64 | 102 | 166 | 61.4% | 3/3 | +22.2% |
| cpu-trim-pack-span-long-fit-margin | 256 → 64 | 77 | 153 | 50.3% | 3/3 | +10.4% |
| cpu-trim-pack-span-long-fit-margin | 21 code → 96 | 216 | 249 | 86.7% | 3/3 | +49.0% |
| cpu-trim-pack-span-long-fit-margin | 88 copy → 48 | 126 | 129 | 97.7% | 3/3 | +55.2% |
| cpu-trim-pack-span-long-fit-margin | 323 edit → 112 | 318 | 318 | 100.0% | 3/3 | +60.9% |
