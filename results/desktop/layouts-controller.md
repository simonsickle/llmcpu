# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Gate fuses two tanh calls with the residual mix. Rank combines the gate with both 64-wide projections. Short uses the same fused projections and omits zero low bits from eligible weights during decode.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 422.5 | 422.5 | 50.8 | 60.4 | 18.96 | 0.786 | 0.769–0.884 | — | — |
| 32 → 8 | cpu-op-gate | 435.3 | 435.3 | 50.2 | 56.6 | 19.52 | 0.802 | 0.781–0.859 | -0.72% | 4/8 |
| 32 → 8 | cpu-op-rank | 412.4 | 412.4 | 50.4 | 57.6 | 19.35 | 0.773 | 0.767–0.809 | +1.68% | 6/8 |
| 32 → 8 | cpu-op-short | 416.3 | 416.3 | 49.3 | 53.5 | 19.94 | 0.771 | 0.757–0.816 | +2.45% | 7/8 |
| 32 → 64 | cpu | 416.9 | 416.9 | 51.3 | 57.1 | 19.14 | 3.712 | 3.673–3.776 | — | — |
| 32 → 64 | cpu-op-gate | 423.2 | 423.2 | 50.7 | 57.1 | 19.33 | 3.679 | 3.650–3.773 | +1.01% | 6/8 |
| 32 → 64 | cpu-op-rank | 412.0 | 412.0 | 50.4 | 56.9 | 19.52 | 3.668 | 3.614–3.736 | +1.36% | 7/8 |
| 32 → 64 | cpu-op-short | 420.6 | 420.6 | 49.9 | 56.8 | 19.55 | 3.653 | 3.621–3.672 | +1.91% | 8/8 |
| 256 → 8 | cpu | 1755.6 | 1755.6 | 53.0 | 61.5 | 18.43 | 2.139 | 2.116–2.332 | — | — |
| 256 → 8 | cpu-op-gate | 1779.4 | 1779.4 | 52.5 | 60.9 | 18.46 | 2.156 | 2.118–2.340 | -1.18% | 4/8 |
| 256 → 8 | cpu-op-rank | 1740.4 | 1740.4 | 52.8 | 60.8 | 18.47 | 2.138 | 2.077–2.595 | +0.59% | 5/8 |
| 256 → 8 | cpu-op-short | 1811.3 | 1811.3 | 51.6 | 61.4 | 18.82 | 2.181 | 2.069–2.354 | -2.08% | 4/8 |
| 256 → 64 | cpu | 1803.4 | 1803.4 | 52.9 | 60.2 | 18.50 | 5.278 | 5.156–5.464 | — | — |
| 256 → 64 | cpu-op-gate | 1761.0 | 1761.0 | 52.5 | 60.0 | 18.49 | 5.160 | 5.118–5.440 | +1.26% | 6/8 |
| 256 → 64 | cpu-op-rank | 1736.5 | 1736.5 | 52.3 | 59.7 | 18.63 | 5.125 | 5.069–5.174 | +3.25% | 8/8 |
| 256 → 64 | cpu-op-short | 1760.0 | 1760.0 | 51.9 | 60.9 | 18.67 | 5.145 | 5.083–5.243 | +2.37% | 7/8 |
| 1024 → 8 | cpu | 7190.3 | 7190.3 | 58.6 | 67.5 | 16.52 | 7.614 | 7.371–7.720 | — | — |
| 1024 → 8 | cpu-op-gate | 7095.3 | 7095.3 | 57.4 | 67.8 | 16.90 | 7.514 | 7.383–7.960 | +0.54% | 5/8 |
| 1024 → 8 | cpu-op-rank | 6977.5 | 6977.5 | 58.3 | 68.4 | 16.48 | 7.399 | 7.279–7.734 | +2.14% | 5/8 |
| 1024 → 8 | cpu-op-short | 7111.3 | 7111.3 | 57.7 | 67.5 | 16.79 | 7.519 | 7.328–8.584 | +0.60% | 4/8 |
| 1024 → 64 | cpu | 7123.4 | 7123.4 | 57.2 | 64.7 | 17.20 | 10.836 | 10.631–11.041 | — | — |
| 1024 → 64 | cpu-op-gate | 7063.4 | 7063.4 | 56.7 | 65.2 | 17.21 | 10.725 | 10.614–11.213 | +0.86% | 4/8 |
| 1024 → 64 | cpu-op-rank | 6938.9 | 6938.9 | 56.4 | 64.6 | 17.36 | 10.579 | 10.469–10.932 | +2.24% | 7/8 |
| 1024 → 64 | cpu-op-short | 6953.9 | 6953.9 | 55.9 | 63.6 | 17.52 | 10.562 | 10.485–10.991 | +2.15% | 6/8 |
