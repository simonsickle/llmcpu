# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Recent with fit, sign or quad uses the main model’s bounded search and builds the next draft list from its surviving exact scores, prompt tokens and reserved rows. The full-head control remains eligible to propose different guesses.

Block compares every possible prefix of a generated DSpark block, including keeping only the committed anchor. Its cost includes draft generation for all lengths. Adaptive can also skip an entire future block after several expensive guesses. See [the prefix policy](matrix-methods.md#choosing-after-a-complete-block).

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Margin times two direct steps, then pauses drafts when their cost exceeds the time saved on accepted tokens. Three consecutive target score gaps of at least two can end a pause early. The target alone still decides acceptance.

Hybrid-span tries a copy, edit or numeric continuation of up to 511 tokens. If no match is found, the neural head uses its own cap. Trim and block allow up to seven guesses, or fifteen for trim engines with long in their name.

CPU-exact and the engines with pack in their name use the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All CPU variants use the same additional kernels from `--tuned-ops` with these `LLMCPU_` settings, `CONV4=1`, `CTRL=3`, `DEPTH_MIX=1`, `GROUPED_KV=1`, `RMS=2`, `STREAM_ROWS=7`, `TOP_K=1`.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-pack-fit | 0.386 | 1.667 | 3.877 | 3.988 | Paris |
| cpu-block-pack-span-fit | 0.720 | 2.446 | 4.614 | 4.772 | Paris |
| cpu-block-pack-span-fit-adaptive | 0.686 | 2.030 | 4.137 | 4.282 | Paris |
| cpu-block-pack-span-fit-margin | 0.679 | 2.440 | 4.798 | 4.798 | Paris |

| Tokens in → out | cpu-pack-fit end s | cpu-block-pack-span-fit end s | cpu-block-pack-span-fit-adaptive end s | cpu-block-pack-span-fit-margin end s | cpu-pack-fit / cpu-block-pack-span-fit | Same IDs |
|---|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.172 | 3.928 | 3.673 | 3.797 | 0.81× | 3/3 |
| 256 → 64 | 4.478 | 5.110 | 4.931 | 4.918 | 0.88× | 3/3 |
| 26 code → 96 | 4.527 | 3.236 | 3.338 | 3.211 | 1.40× | 3/3 |
| 92 copy → 48 | 2.868 | 1.464 | 1.550 | 1.507 | 1.96× | 3/3 |
| 379 edit → 112 | 7.096 | 3.585 | 3.384 | 3.363 | 1.98× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-pack-fit and cpu-block-pack-span-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-pack-fit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-pack-fit | 32 → 64 | 350.8 | 350.8 | 43.2 | 49.8 | 68.4 | 22.33 | 3.172 | 3.103–20.810 | — |
| cpu-block-pack-span-fit | 32 → 64 | 373.2 | 373.2 | 63.7 | 158.3 | 208.3 | 17.77 | 3.928 | 3.855–4.103 | 3/3 |
| cpu-block-pack-span-fit-adaptive | 32 → 64 | 379.9 | 379.9 | 45.5 | 126.6 | 185.4 | 19.13 | 3.673 | 3.587–3.898 | 3/3 |
| cpu-block-pack-span-fit-margin | 32 → 64 | 375.9 | 375.9 | 45.7 | 111.9 | 186.8 | 19.35 | 3.797 | 3.532–3.895 | 3/3 |
| cpu-pack-fit | 256 → 64 | 1637.7 | 1637.7 | 44.0 | 50.7 | 58.8 | 22.17 | 4.478 | 4.211–4.568 | — |
| cpu-block-pack-span-fit | 256 → 64 | 1388.3 | 1388.3 | 65.6 | 161.9 | 200.3 | 16.92 | 5.110 | 5.076–5.563 | 3/3 |
| cpu-block-pack-span-fit-adaptive | 256 → 64 | 1514.0 | 1514.0 | 48.8 | 133.8 | 184.7 | 17.91 | 4.931 | 4.928–5.297 | 3/3 |
| cpu-block-pack-span-fit-margin | 256 → 64 | 1448.8 | 1448.8 | 46.9 | 130.7 | 225.5 | 18.80 | 4.918 | 4.790–5.089 | 3/3 |
| cpu-pack-fit | 26 code → 96 | 316.9 | 406.7 | 42.8 | 49.4 | 131.6 | 22.48 | 4.527 | 4.526–5.061 | — |
| cpu-block-pack-span-fit | 26 code → 96 | 334.8 | 419.0 | 0.0 | 165.8 | 216.6 | 33.22 | 3.236 | 3.076–3.257 | 3/3 |
| cpu-block-pack-span-fit-adaptive | 26 code → 96 | 365.0 | 459.0 | 0.0 | 165.2 | 204.8 | 31.95 | 3.338 | 3.117–3.536 | 3/3 |
| cpu-block-pack-span-fit-margin | 26 code → 96 | 367.4 | 462.4 | 0.0 | 165.2 | 182.9 | 32.95 | 3.211 | 3.141–3.251 | 3/3 |
| cpu-pack-fit | 92 copy → 48 | 803.5 | 803.5 | 43.0 | 48.7 | 51.6 | 22.78 | 2.868 | 2.836–2.943 | — |
| cpu-block-pack-span-fit | 92 copy → 48 | 801.7 | 801.7 | 0.0 | 154.5 | 268.6 | 71.41 | 1.464 | 1.448–1.473 | 3/3 |
| cpu-block-pack-span-fit-adaptive | 92 copy → 48 | 785.6 | 785.6 | 0.0 | 149.1 | 328.6 | 62.30 | 1.550 | 1.507–1.575 | 3/3 |
| cpu-block-pack-span-fit-margin | 92 copy → 48 | 803.8 | 803.8 | 0.0 | 124.4 | 345.2 | 65.64 | 1.507 | 1.490–1.721 | 3/3 |
| cpu-pack-fit | 379 edit → 112 | 2012.6 | 2063.9 | 44.3 | 51.2 | 70.0 | 21.81 | 7.096 | 7.008–7.107 | — |
| cpu-block-pack-span-fit | 379 edit → 112 | 2165.0 | 2386.5 | 0.0 | 0.1 | 642.4 | 78.30 | 3.585 | 3.562–4.118 | 3/3 |
| cpu-block-pack-span-fit-adaptive | 379 edit → 112 | 2110.8 | 2313.5 | 0.0 | 0.1 | 567.0 | 87.35 | 3.384 | 3.302–3.541 | 3/3 |
| cpu-block-pack-span-fit-margin | 379 edit → 112 | 2087.2 | 2289.4 | 0.0 | 0.1 | 560.5 | 87.06 | 3.363 | 3.266–3.455 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu-pack-fit | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-block-pack-span-fit | 32 → 64 | 84 | 231 | 36.4% | 3/3 | -23.8% |
| cpu-block-pack-span-fit | 256 → 64 | 81 | 243 | 33.3% | 3/3 | -14.1% |
| cpu-block-pack-span-fit | 26 code → 96 | 225 | 285 | 78.9% | 3/3 | +28.5% |
| cpu-block-pack-span-fit | 92 copy → 48 | 132 | 132 | 100.0% | 3/3 | +49.0% |
| cpu-block-pack-span-fit | 379 edit → 112 | 324 | 330 | 98.2% | 3/3 | +49.5% |
| cpu-block-pack-span-fit-adaptive | 32 → 64 | 62 | 161 | 38.5% | 3/3 | -15.8% |
| cpu-block-pack-span-fit-adaptive | 256 → 64 | 51 | 160 | 31.9% | 3/3 | -10.1% |
| cpu-block-pack-span-fit-adaptive | 26 code → 96 | 217 | 282 | 77.0% | 3/3 | +26.3% |
| cpu-block-pack-span-fit-adaptive | 92 copy → 48 | 126 | 126 | 100.0% | 3/3 | +45.9% |
| cpu-block-pack-span-fit-adaptive | 379 edit → 112 | 324 | 330 | 98.2% | 3/3 | +52.3% |
| cpu-block-pack-span-fit-margin | 32 → 64 | 45 | 130 | 34.6% | 3/3 | -19.7% |
| cpu-block-pack-span-fit-margin | 256 → 64 | 43 | 133 | 32.3% | 3/3 | -9.8% |
| cpu-block-pack-span-fit-margin | 26 code → 96 | 218 | 281 | 77.6% | 3/3 | +29.1% |
| cpu-block-pack-span-fit-margin | 92 copy → 48 | 126 | 126 | 100.0% | 3/3 | +47.5% |
| cpu-block-pack-span-fit-margin | 379 edit → 112 | 324 | 330 | 98.2% | 3/3 | +52.6% |
