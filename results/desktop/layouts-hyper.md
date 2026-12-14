# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares. Streams groups four residual streams in contiguous strips with scalar expf and vector mixing. Sigmoid adds a guarded polynomial and a one-time comparison with the local scalar library on both signs of every binary32 magnitude in [2⁻¹², 32). Delta combines a recurrent state update with the next token’s key projection. The order of the individual FP32 dot products stays fixed.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

The cpu-op-sigmoid server checked all 285,212,672 gate inputs in 121.2 ms before measurement.

The cpu-op-rms+delta+sigmoid server checked all 285,212,672 gate inputs in 132.5 ms before measurement.

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 243.0 | 243.0 | 45.1 | 49.4 | 21.70 | 0.568 | 0.551–0.612 | — | — |
| 32 → 8 | cpu-op-streams | 240.8 | 240.8 | 45.1 | 51.1 | 21.42 | 0.568 | 0.555–0.600 | +1.33% | 5/8 |
| 32 → 8 | cpu-op-sigmoid | 233.9 | 233.9 | 44.6 | 50.7 | 21.89 | 0.555 | 0.547–0.582 | +2.45% | 7/8 |
| 32 → 8 | cpu-op-rms+delta+sigmoid | 236.3 | 236.3 | 44.6 | 47.7 | 22.09 | 0.552 | 0.540–0.585 | +2.75% | 6/8 |
| 32 → 64 | cpu | 248.8 | 248.8 | 45.1 | 51.9 | 21.77 | 3.165 | 3.120–3.414 | — | — |
| 32 → 64 | cpu-op-streams | 250.1 | 250.1 | 45.2 | 52.8 | 21.38 | 3.208 | 3.123–3.272 | +0.37% | 4/8 |
| 32 → 64 | cpu-op-sigmoid | 237.3 | 237.3 | 45.0 | 53.2 | 21.56 | 3.171 | 3.112–3.250 | -0.28% | 3/8 |
| 32 → 64 | cpu-op-rms+delta+sigmoid | 234.5 | 234.5 | 44.7 | 51.7 | 21.79 | 3.131 | 3.073–3.207 | +1.27% | 6/8 |
| 256 → 8 | cpu | 1212.2 | 1212.2 | 45.8 | 50.5 | 21.51 | 1.545 | 1.491–1.714 | — | — |
| 256 → 8 | cpu-op-streams | 1193.6 | 1193.6 | 45.4 | 49.3 | 21.58 | 1.518 | 1.466–1.986 | +3.09% | 5/8 |
| 256 → 8 | cpu-op-sigmoid | 1150.5 | 1150.5 | 45.5 | 51.2 | 21.39 | 1.485 | 1.459–1.766 | +3.81% | 6/8 |
| 256 → 8 | cpu-op-rms+delta+sigmoid | 1081.2 | 1081.2 | 45.3 | 48.9 | 21.78 | 1.401 | 1.353–1.592 | +9.68% | 7/8 |
| 256 → 64 | cpu | 1161.0 | 1161.0 | 45.4 | 50.8 | 21.59 | 4.074 | 4.046–4.382 | — | — |
| 256 → 64 | cpu-op-streams | 1176.5 | 1176.5 | 45.4 | 50.8 | 21.66 | 4.123 | 4.036–4.375 | -0.28% | 4/8 |
| 256 → 64 | cpu-op-sigmoid | 1195.1 | 1195.1 | 45.2 | 51.0 | 21.62 | 4.107 | 4.024–4.516 | +0.40% | 5/8 |
| 256 → 64 | cpu-op-rms+delta+sigmoid | 1059.7 | 1059.7 | 45.3 | 50.6 | 21.58 | 3.993 | 3.944–4.173 | +1.89% | 8/8 |
| 1024 → 8 | cpu | 4709.0 | 4709.0 | 47.9 | 51.5 | 20.61 | 5.052 | 4.976–5.706 | — | — |
| 1024 → 8 | cpu-op-streams | 4641.0 | 4641.0 | 48.3 | 55.1 | 20.28 | 4.994 | 4.836–5.071 | +1.11% | 6/8 |
| 1024 → 8 | cpu-op-sigmoid | 4679.8 | 4679.8 | 47.8 | 51.5 | 20.67 | 5.017 | 4.895–5.249 | +0.99% | 5/8 |
| 1024 → 8 | cpu-op-rms+delta+sigmoid | 4209.5 | 4209.5 | 48.1 | 53.1 | 20.46 | 4.548 | 4.386–4.748 | +10.48% | 8/8 |
| 1024 → 64 | cpu | 4685.1 | 4685.1 | 47.4 | 54.7 | 20.47 | 7.750 | 7.633–7.823 | — | — |
| 1024 → 64 | cpu-op-streams | 4560.3 | 4560.3 | 47.5 | 54.0 | 20.54 | 7.637 | 7.534–7.862 | +0.95% | 6/8 |
| 1024 → 64 | cpu-op-sigmoid | 4600.2 | 4600.2 | 47.0 | 52.3 | 20.85 | 7.624 | 7.474–7.851 | +1.42% | 5/8 |
| 1024 → 64 | cpu-op-rms+delta+sigmoid | 4169.5 | 4169.5 | 46.9 | 53.6 | 20.85 | 7.206 | 7.060–7.760 | +5.96% | 8/8 |
