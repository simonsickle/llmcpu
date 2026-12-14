# Interleaved measurements of Qwen4 full MTP with and without Q4_0 assembly

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both servers use the three-token MTP predictor with all vocabulary rows. The cpu-q40 server uses the signed-nibble AVX-VNNI projection. The cpu control uses the original dot products. All trials of each case must agree on the proposed and accepted counts and on every output token. Neither runs shadow scoring.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the cpu baseline in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 254.1 | 254.1 | 0.0 | 106.1 | 27.31 | 0.810 | 0.761–0.960 | — | — |
| 32 → 16 | cpu-q40 | 258.1 | 258.1 | 0.0 | 108.4 | 25.87 | 0.835 | 0.784–0.904 | -0.95% | 3/6 |
| 32 → 128 | cpu | 260.3 | 260.3 | 0.0 | 100.5 | 26.68 | 5.021 | 4.945–5.112 | — | — |
| 32 → 128 | cpu-q40 | 258.2 | 258.2 | 0.0 | 97.4 | 26.85 | 4.996 | 4.850–5.062 | +0.97% | 4/6 |
| 512 → 16 | cpu | 2416.6 | 2416.6 | 0.0 | 117.6 | 31.77 | 2.887 | 2.765–3.065 | — | — |
| 512 → 16 | cpu-q40 | 2393.2 | 2393.2 | 0.0 | 107.3 | 33.66 | 2.871 | 2.804–3.129 | -1.09% | 2/6 |
| 512 → 128 | cpu | 2398.1 | 2398.1 | 0.0 | 99.9 | 28.13 | 6.887 | 6.809–6.961 | — | — |
| 512 → 128 | cpu-q40 | 2370.8 | 2370.8 | 0.0 | 97.7 | 28.96 | 6.812 | 6.711–7.040 | +1.24% | 4/6 |
