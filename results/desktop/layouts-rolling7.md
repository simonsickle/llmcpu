# Interleaved measurements of Qwen4 variable-length MTP verification

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

The model proposes up to 7 guesses from recent candidates. It chooses a prefix using observed draft and verification time. Consequently proposal counts may differ across runs. All delivered tokens must still match. The control uses the original layout. The three width limits enable transposed Q8_0 inputs for every verification group from two positions to the stated limit, including the anchor. Larger groups use the control layout. The second table sums counts across rounds and lists kernel widths observed during the entire session.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 265.6 | 265.6 | 0.0 | 84.4 | 31.36 | 2.270 | 2.246–2.535 | — | — |
| 32 → 64 | cpu-width4 | 266.0 | 266.0 | 0.0 | 80.6 | 32.45 | 2.200 | 2.090–2.292 | +5.44% | 7/8 |
| 32 → 64 | cpu-width7 | 282.5 | 282.5 | 0.0 | 81.6 | 33.93 | 2.119 | 2.085–2.307 | +7.45% | 7/8 |
| 32 → 64 | cpu-width8 | 263.8 | 263.8 | 0.0 | 80.6 | 33.65 | 2.145 | 2.033–2.262 | +7.29% | 8/8 |
| 256 → 64 | cpu | 1265.7 | 1265.7 | 51.2 | 92.6 | 25.98 | 3.693 | 3.620–3.761 | — | — |
| 256 → 64 | cpu-width4 | 1271.0 | 1271.0 | 51.2 | 94.5 | 27.37 | 3.584 | 3.455–3.700 | +3.61% | 7/8 |
| 256 → 64 | cpu-width7 | 1283.9 | 1283.9 | 51.4 | 86.9 | 28.28 | 3.553 | 3.390–3.681 | +3.61% | 8/8 |
| 256 → 64 | cpu-width8 | 1274.4 | 1274.4 | 51.7 | 89.4 | 28.10 | 3.520 | 3.489–3.650 | +4.09% | 8/8 |

| Input → output | Layout | Accepted | Proposed | Verification widths seen by transposed kernels in session |
|---|---|---:|---:|---|
| 32 → 64 | cpu | 288 | 457 | — |
| 32 → 64 | cpu-width4 | 288 | 456 | 2, 3, 4 |
| 32 → 64 | cpu-width7 | 288 | 456 | 2, 3, 4, 5, 6 |
| 32 → 64 | cpu-width8 | 288 | 456 | 2, 3, 4, 5, 6, 8 |
| 256 → 64 | cpu | 242 | 442 | — |
| 256 → 64 | cpu-width4 | 239 | 441 | 2, 3, 4 |
| 256 → 64 | cpu-width7 | 239 | 442 | 2, 3, 4, 5, 6 |
| 256 → 64 | cpu-width8 | 241 | 444 | 2, 3, 4, 5, 6, 8 |
