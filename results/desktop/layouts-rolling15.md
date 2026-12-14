# Interleaved measurements of Qwen4 variable-length MTP verification

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

The model proposes up to 15 guesses from recent candidates. It chooses a prefix using observed draft and verification time. Consequently proposal counts may differ across runs. All delivered tokens must still match. The control uses the original layout. The three width limits enable transposed Q8_0 inputs for every verification group from two positions to the stated limit, including the anchor. Larger groups use the control layout. The second table sums counts across rounds and lists kernel widths observed during the entire session.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 259.7 | 259.7 | 0.0 | 89.4 | 30.17 | 2.342 | 2.232–2.582 | — | — |
| 32 → 64 | cpu-width4 | 253.7 | 253.7 | 0.0 | 96.1 | 31.61 | 2.247 | 2.157–2.323 | +4.07% | 7/8 |
| 32 → 64 | cpu-width7 | 266.7 | 266.7 | 0.0 | 83.8 | 32.36 | 2.219 | 2.077–2.327 | +6.24% | 7/8 |
| 32 → 64 | cpu-width8 | 271.8 | 271.8 | 0.0 | 80.4 | 33.66 | 2.153 | 2.071–2.271 | +7.71% | 8/8 |
| 256 → 64 | cpu | 1237.9 | 1237.9 | 51.6 | 97.3 | 25.72 | 3.701 | 3.645–3.895 | — | — |
| 256 → 64 | cpu-width4 | 1265.1 | 1265.1 | 51.6 | 99.0 | 27.82 | 3.562 | 3.440–3.756 | +4.10% | 7/8 |
| 256 → 64 | cpu-width7 | 1283.7 | 1283.7 | 51.8 | 90.6 | 27.87 | 3.570 | 3.427–3.803 | +2.77% | 8/8 |
| 256 → 64 | cpu-width8 | 1316.9 | 1316.9 | 51.7 | 86.7 | 28.24 | 3.546 | 3.442–3.934 | +3.68% | 7/8 |

| Input → output | Layout | Accepted | Proposed | Verification widths seen by transposed kernels in session |
|---|---|---:|---:|---|
| 32 → 64 | cpu | 288 | 456 | — |
| 32 → 64 | cpu-width4 | 288 | 456 | 2, 3, 4 |
| 32 → 64 | cpu-width7 | 288 | 456 | 2, 3, 4, 5, 6 |
| 32 → 64 | cpu-width8 | 288 | 456 | 2, 3, 4, 5, 6, 8 |
| 256 → 64 | cpu | 240 | 440 | — |
| 256 → 64 | cpu-width4 | 243 | 445 | 2, 3, 4 |
| 256 → 64 | cpu-width7 | 238 | 442 | 2, 3, 4, 5, 6 |
| 256 → 64 | cpu-width8 | 240 | 442 | 2, 3, 4, 5, 6, 8 |
