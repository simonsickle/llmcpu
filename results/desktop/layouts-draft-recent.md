# Interleaved measurements of Qwen4 recent MTP with and without Q4_0 assembly

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both servers use the three-token MTP predictor with recent candidates and a fixed 4,096-token prefix. The cpu-q40 server uses the signed-nibble AVX-VNNI projection. The cpu control uses the original dot products. All trials of each case must agree on the proposed and accepted counts and on every output token. Neither runs shadow scoring.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the cpu baseline in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 260.5 | 260.5 | 0.0 | 93.3 | 29.46 | 0.772 | 0.709–0.817 | — | — |
| 32 → 16 | cpu-q40 | 256.6 | 256.6 | 0.0 | 85.1 | 31.88 | 0.730 | 0.718–0.858 | +0.16% | 3/6 |
| 32 → 128 | cpu | 269.2 | 269.2 | 0.0 | 86.7 | 30.25 | 4.474 | 4.364–4.789 | — | — |
| 32 → 128 | cpu-q40 | 252.6 | 252.6 | 0.0 | 88.5 | 30.64 | 4.423 | 4.317–4.506 | +2.38% | 5/6 |
| 512 → 16 | cpu | 2417.0 | 2417.0 | 0.0 | 93.4 | 35.16 | 2.831 | 2.782–3.047 | — | — |
| 512 → 16 | cpu-q40 | 2370.5 | 2370.5 | 0.0 | 93.2 | 35.54 | 2.796 | 2.763–3.050 | +0.42% | 3/6 |
| 512 → 128 | cpu | 2423.4 | 2423.4 | 0.0 | 88.4 | 32.44 | 6.358 | 6.282–6.416 | — | — |
| 512 → 128 | cpu-q40 | 2503.1 | 2503.1 | 0.0 | 87.4 | 32.35 | 6.403 | 6.186–6.516 | -1.03% | 1/6 |
