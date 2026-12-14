# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Stage labels identify the BF16 operand widened once per tile. Balanced retains tokens through width 512 and weights for wider matrices.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 265.6 | 265.6 | 45.5 | 50.8 | 21.19 | 0.603 | 0.563–0.702 | — | — |
| 32 → 8 | cpu-stage-weights | 261.6 | 261.6 | 45.4 | 48.7 | 21.23 | 0.598 | 0.572–0.639 | -1.56% | 3/8 |
| 32 → 8 | cpu-stage-tokens | 261.1 | 261.1 | 45.7 | 49.8 | 21.32 | 0.598 | 0.567–0.634 | +0.39% | 4/8 |
| 32 → 8 | cpu-stage-balanced | 250.6 | 250.6 | 45.4 | 49.2 | 21.56 | 0.577 | 0.553–0.615 | +5.98% | 6/8 |
| 128 → 8 | cpu | 723.2 | 723.2 | 45.7 | 49.8 | 21.64 | 1.059 | 1.017–1.142 | — | — |
| 128 → 8 | cpu-stage-weights | 695.1 | 695.1 | 46.5 | 50.3 | 21.35 | 1.025 | 1.009–1.050 | +2.03% | 7/8 |
| 128 → 8 | cpu-stage-tokens | 702.3 | 702.3 | 45.7 | 51.3 | 21.21 | 1.033 | 1.008–1.091 | +0.81% | 4/8 |
| 128 → 8 | cpu-stage-balanced | 704.8 | 704.8 | 45.8 | 50.3 | 21.34 | 1.037 | 1.004–1.106 | -0.89% | 3/8 |
| 512 → 8 | cpu | 2254.1 | 2254.1 | 46.4 | 52.3 | 21.04 | 2.588 | 2.558–7.993 | — | — |
| 512 → 8 | cpu-stage-weights | 2229.3 | 2229.3 | 46.2 | 50.6 | 21.36 | 2.562 | 2.545–2.623 | +1.00% | 7/8 |
| 512 → 8 | cpu-stage-tokens | 2342.8 | 2342.8 | 46.2 | 50.8 | 21.18 | 2.684 | 2.578–2.975 | -1.75% | 3/8 |
| 512 → 8 | cpu-stage-balanced | 2234.1 | 2234.1 | 46.3 | 51.0 | 21.18 | 2.590 | 2.550–2.716 | +0.95% | 6/8 |
| 1024 → 8 | cpu | 4667.6 | 4667.6 | 47.7 | 53.3 | 20.62 | 5.006 | 4.913–5.284 | — | — |
| 1024 → 8 | cpu-stage-weights | 4716.4 | 4716.4 | 47.8 | 52.1 | 20.64 | 5.057 | 4.935–5.093 | -1.25% | 3/8 |
| 1024 → 8 | cpu-stage-tokens | 4801.3 | 4801.3 | 47.8 | 53.1 | 20.56 | 5.140 | 4.977–5.318 | -3.19% | 2/8 |
| 1024 → 8 | cpu-stage-balanced | 4626.8 | 4626.8 | 49.4 | 55.8 | 19.92 | 4.998 | 4.945–5.236 | -0.15% | 4/8 |
