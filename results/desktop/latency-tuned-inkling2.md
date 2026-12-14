# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Recent with fit, sign or quad uses the main model’s bounded search and builds the next draft list from its surviving exact scores, prompt tokens and reserved rows. The full-head control remains eligible to propose different guesses.

Block compares every possible prefix of a generated DSpark block, including keeping only the committed anchor. Its cost includes draft generation for all lengths. Adaptive can also skip an entire future block after several expensive guesses. See [the prefix policy](matrix-methods.md#choosing-after-a-complete-block).

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Hybrid-span tries a copy, edit or numeric continuation of up to 511 tokens. If no match is found, the neural head uses its own cap. Trim and block allow up to seven guesses, or fifteen for trim engines with long in their name.

CPU-exact and the engines with pack in their name use the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All CPU variants use the same additional kernels from `--tuned-ops` with these `LLMCPU_` settings, `CONV4=1`, `CTRL=3`, `DEPTH_MIX=1`, `GROUPED_KV=1`, `RMS=2`, `STREAM_ROWS=7`, `TOP_K=1`.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.360 | 2.022 | 4.412 | 4.516 | Paris |
| cpu-block-pack-span-fit | 0.694 | 1.943 | 4.138 | 4.295 | Paris |
| cpu-pack-hybrid-fit | 0.675 | 2.046 | 4.327 | 4.475 | Paris |
| cpu-pack-fit | 0.374 | 1.600 | 3.707 | 3.815 | Paris |
| cuda | 6.823 | 6.946 | 7.179 | 7.194 | Paris |

| Tokens in → out | cpu end s | cpu-block-pack-span-fit end s | cpu-pack-hybrid-fit end s | cpu-pack-fit end s | cuda end s | cpu / cpu-block-pack-span-fit | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.576 | 3.987 | 4.408 | 3.382 | 0.563 | 0.90× | 6.35× | 2/2 |
| 256 → 64 | 4.701 | 5.217 | 5.949 | 4.395 | 0.609 | 0.90× | 7.72× | 2/2 |
| 26 code → 96 | 5.135 | 3.117 | 3.578 | 4.565 | 0.808 | 1.65× | 6.36× | 2/2 |
| 92 copy → 48 | 3.075 | 1.467 | 1.440 | 2.865 | 0.453 | 2.10× | 6.79× | 2/2 |
| 379 edit → 112 | 7.637 | 3.305 | 3.397 | 6.990 | 0.984 | 2.31× | 7.76× | 2/2 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-block-pack-span-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 469.9 | 469.9 | 48.4 | 54.8 | 62.8 | 20.31 | 3.576 | 3.363–3.788 | — |
| cpu-block-pack-span-fit | 32 → 64 | 442.9 | 442.9 | 64.0 | 147.2 | 198.9 | 17.78 | 3.987 | 3.895–4.080 | 2/2 |
| cpu-pack-hybrid-fit | 32 → 64 | 432.9 | 432.9 | 63.1 | 137.8 | 199.1 | 15.85 | 4.408 | 4.289–4.528 | 2/2 |
| cpu-pack-fit | 32 → 64 | 442.2 | 442.2 | 43.7 | 67.0 | 96.1 | 21.53 | 3.382 | 3.112–3.652 | 2/2 |
| cuda | 32 → 64 | 54.7 | 54.7 | 7.8 | 8.0 | 25.4 | 124.01 | 0.563 | 0.561–0.565 | 0/2 |
| cpu | 256 → 64 | 1566.3 | 1566.3 | 48.5 | 56.8 | 68.9 | 20.10 | 4.701 | 4.577–4.826 | — |
| cpu-block-pack-span-fit | 256 → 64 | 1446.0 | 1446.0 | 66.9 | 147.1 | 196.8 | 16.71 | 5.217 | 5.207–5.226 | 2/2 |
| cpu-pack-hybrid-fit | 256 → 64 | 1458.5 | 1458.5 | 113.6 | 160.5 | 222.7 | 14.03 | 5.949 | 5.833–6.065 | 2/2 |
| cpu-pack-fit | 256 → 64 | 1482.7 | 1482.7 | 43.9 | 49.6 | 146.6 | 21.64 | 4.395 | 4.363–4.426 | 2/2 |
| cuda | 256 → 64 | 102.8 | 102.8 | 7.8 | 8.1 | 19.5 | 124.40 | 0.609 | 0.609–0.609 | 0/2 |
| cpu | 26 code → 96 | 418.6 | 519.9 | 48.2 | 57.3 | 81.9 | 20.18 | 5.135 | 4.833–5.436 | — |
| cpu-block-pack-span-fit | 26 code → 96 | 355.3 | 441.5 | 0.0 | 165.5 | 191.8 | 34.41 | 3.117 | 3.073–3.161 | 2/2 |
| cpu-pack-hybrid-fit | 26 code → 96 | 330.5 | 450.1 | 0.0 | 126.1 | 151.6 | 29.26 | 3.578 | 3.553–3.602 | 2/2 |
| cpu-pack-fit | 26 code → 96 | 381.1 | 469.7 | 42.8 | 52.1 | 59.7 | 22.72 | 4.565 | 4.475–4.655 | 2/2 |
| cuda | 26 code → 96 | 49.9 | 82.3 | 7.8 | 8.0 | 24.3 | 125.36 | 0.808 | 0.802–0.814 | 2/2 |
| cpu | 92 copy → 48 | 794.0 | 794.0 | 47.1 | 54.3 | 79.2 | 20.61 | 3.075 | 3.059–3.091 | — |
| cpu-block-pack-span-fit | 92 copy → 48 | 797.5 | 797.5 | 0.0 | 156.2 | 276.2 | 70.27 | 1.467 | 1.466–1.468 | 2/2 |
| cpu-pack-hybrid-fit | 92 copy → 48 | 788.9 | 788.9 | 0.0 | 126.3 | 287.0 | 72.30 | 1.440 | 1.408–1.471 | 2/2 |
| cpu-pack-fit | 92 copy → 48 | 794.7 | 794.7 | 43.0 | 48.3 | 52.7 | 22.71 | 2.865 | 2.835–2.895 | 2/2 |
| cuda | 92 copy → 48 | 68.8 | 68.8 | 7.8 | 8.0 | 24.2 | 122.52 | 0.453 | 0.451–0.454 | 2/2 |
| cpu | 379 edit → 112 | 2081.3 | 2135.5 | 48.4 | 56.1 | 91.8 | 19.98 | 7.637 | 7.538–7.735 | — |
| cpu-block-pack-span-fit | 379 edit → 112 | 2041.4 | 2259.1 | 0.0 | 0.1 | 529.5 | 88.17 | 3.305 | 3.245–3.366 | 2/2 |
| cpu-pack-hybrid-fit | 379 edit → 112 | 2154.7 | 2361.7 | 0.0 | 0.0 | 530.5 | 89.55 | 3.397 | 3.260–3.533 | 2/2 |
| cpu-pack-fit | 379 edit → 112 | 2001.3 | 2052.6 | 44.1 | 49.9 | 57.5 | 22.25 | 6.990 | 6.984–6.996 | 2/2 |
| cuda | 379 edit → 112 | 102.4 | 121.7 | 7.8 | 8.0 | 19.2 | 125.92 | 0.984 | 0.974–0.994 | 2/2 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-block-pack-span-fit | 32 → 64 | 56 | 154 | 36.4% | 2/2 | -11.5% |
| cpu-block-pack-span-fit | 256 → 64 | 54 | 161 | 33.5% | 2/2 | -11.0% |
| cpu-block-pack-span-fit | 26 code → 96 | 150 | 190 | 78.9% | 2/2 | +39.3% |
| cpu-block-pack-span-fit | 92 copy → 48 | 88 | 88 | 100.0% | 2/2 | +52.3% |
| cpu-block-pack-span-fit | 379 edit → 112 | 216 | 220 | 98.2% | 2/2 | +56.7% |
| cpu-pack-hybrid-fit | 32 → 64 | 62 | 258 | 24.0% | 2/2 | -23.3% |
| cpu-pack-hybrid-fit | 256 → 64 | 56 | 288 | 19.4% | 2/2 | -26.5% |
| cpu-pack-hybrid-fit | 26 code → 96 | 136 | 206 | 66.0% | 2/2 | +30.3% |
| cpu-pack-hybrid-fit | 92 copy → 48 | 88 | 88 | 100.0% | 2/2 | +53.2% |
| cpu-pack-hybrid-fit | 379 edit → 112 | 216 | 220 | 98.2% | 2/2 | +55.5% |
