# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Depth computes the weighted combination of prior Inkling states without copying them. Planes stores each mixed query as a contiguous matrix for the next operation. Pair normalizes controller inputs directly into the two halves of the projection input. Conv accumulates four successive convolution inputs in registers. RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 10 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 433.5 | 433.5 | 51.5 | 55.7 | 19.13 | 0.809 | 0.781–0.852 | — | — |
| 32 → 8 | cpu-op-depth+rms | 401.8 | 401.8 | 50.1 | 54.4 | 19.69 | 0.758 | 0.726–0.791 | +5.76% | 10/10 |
| 32 → 8 | cpu-op-depth+conv+rms | 402.2 | 402.2 | 49.6 | 54.0 | 19.76 | 0.760 | 0.727–0.869 | +5.27% | 8/10 |
| 32 → 8 | cpu-op-depth+planes+conv+rms | 405.0 | 405.0 | 50.0 | 54.2 | 19.77 | 0.760 | 0.733–0.796 | +6.32% | 10/10 |
| 32 → 8 | cpu-op-depth+planes+conv+rms+pair | 402.1 | 402.1 | 49.5 | 55.2 | 19.72 | 0.761 | 0.744–0.812 | +7.67% | 9/10 |
| 32 → 64 | cpu | 429.3 | 429.3 | 51.2 | 58.5 | 19.10 | 3.733 | 3.673–3.907 | — | — |
| 32 → 64 | cpu-op-depth+rms | 389.5 | 389.5 | 49.8 | 56.3 | 19.69 | 3.603 | 3.566–3.664 | +2.95% | 10/10 |
| 32 → 64 | cpu-op-depth+conv+rms | 400.0 | 400.0 | 49.4 | 55.9 | 19.81 | 3.591 | 3.547–3.624 | +3.76% | 10/10 |
| 32 → 64 | cpu-op-depth+planes+conv+rms | 393.6 | 393.6 | 49.7 | 55.4 | 19.57 | 3.612 | 3.553–3.665 | +3.32% | 10/10 |
| 32 → 64 | cpu-op-depth+planes+conv+rms+pair | 386.3 | 386.3 | 49.4 | 56.3 | 19.75 | 3.577 | 3.525–3.674 | +4.14% | 10/10 |
| 256 → 8 | cpu | 1775.6 | 1775.6 | 53.3 | 62.7 | 18.10 | 2.164 | 2.151–2.359 | — | — |
| 256 → 8 | cpu-op-depth+rms | 1429.2 | 1429.2 | 52.2 | 61.3 | 18.62 | 1.806 | 1.764–1.942 | +16.42% | 10/10 |
| 256 → 8 | cpu-op-depth+conv+rms | 1408.9 | 1408.9 | 51.5 | 60.4 | 18.78 | 1.782 | 1.750–1.943 | +18.70% | 10/10 |
| 256 → 8 | cpu-op-depth+planes+conv+rms | 1412.9 | 1412.9 | 51.6 | 60.2 | 18.86 | 1.788 | 1.740–1.919 | +17.34% | 10/10 |
| 256 → 8 | cpu-op-depth+planes+conv+rms+pair | 1406.8 | 1406.8 | 51.5 | 59.4 | 18.77 | 1.780 | 1.748–1.793 | +18.27% | 10/10 |
| 256 → 64 | cpu | 1777.3 | 1777.3 | 53.0 | 60.6 | 18.37 | 5.236 | 5.161–5.361 | — | — |
| 256 → 64 | cpu-op-depth+rms | 1421.1 | 1421.1 | 51.8 | 59.6 | 18.86 | 4.780 | 4.739–4.973 | +8.73% | 10/10 |
| 256 → 64 | cpu-op-depth+conv+rms | 1420.4 | 1420.4 | 51.6 | 58.4 | 19.07 | 4.732 | 4.699–4.929 | +9.69% | 10/10 |
| 256 → 64 | cpu-op-depth+planes+conv+rms | 1426.6 | 1426.6 | 51.5 | 58.7 | 18.85 | 4.745 | 4.684–5.083 | +8.58% | 10/10 |
| 256 → 64 | cpu-op-depth+planes+conv+rms+pair | 1420.5 | 1420.5 | 51.4 | 59.4 | 19.01 | 4.769 | 4.698–4.908 | +9.23% | 10/10 |
| 1024 → 8 | cpu | 7351.6 | 7351.6 | 57.8 | 71.4 | 16.71 | 7.768 | 7.492–8.082 | — | — |
| 1024 → 8 | cpu-op-depth+rms | 5835.8 | 5835.8 | 56.5 | 69.6 | 17.12 | 6.249 | 6.005–6.490 | +19.76% | 10/10 |
| 1024 → 8 | cpu-op-depth+conv+rms | 5684.6 | 5684.6 | 56.1 | 69.9 | 17.11 | 6.102 | 6.019–6.526 | +20.59% | 10/10 |
| 1024 → 8 | cpu-op-depth+planes+conv+rms | 5800.5 | 5800.5 | 56.4 | 67.6 | 17.15 | 6.223 | 6.028–6.488 | +20.35% | 10/10 |
| 1024 → 8 | cpu-op-depth+planes+conv+rms+pair | 5781.8 | 5781.8 | 55.7 | 67.1 | 17.37 | 6.186 | 6.015–6.436 | +19.87% | 10/10 |
| 1024 → 64 | cpu | 7282.9 | 7282.9 | 57.3 | 64.0 | 17.07 | 11.028 | 10.716–11.228 | — | — |
| 1024 → 64 | cpu-op-depth+rms | 5651.8 | 5651.8 | 56.0 | 64.8 | 17.22 | 9.345 | 9.156–9.704 | +14.31% | 10/10 |
| 1024 → 64 | cpu-op-depth+conv+rms | 5681.4 | 5681.4 | 55.7 | 63.4 | 17.51 | 9.279 | 9.132–9.800 | +15.74% | 10/10 |
| 1024 → 64 | cpu-op-depth+planes+conv+rms | 5644.1 | 5644.1 | 55.8 | 64.0 | 17.53 | 9.284 | 9.160–9.512 | +15.11% | 10/10 |
| 1024 → 64 | cpu-op-depth+planes+conv+rms+pair | 5754.9 | 5754.9 | 55.7 | 64.8 | 17.39 | 9.370 | 9.162–9.611 | +14.29% | 10/10 |
