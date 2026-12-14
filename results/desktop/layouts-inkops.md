# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Depth computes the weighted combination of prior Inkling states without copying them. Conv accumulates four successive convolution inputs in registers. RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 437.4 | 437.4 | 51.7 | 58.8 | 18.75 | 0.814 | 0.781–0.902 | — | — |
| 32 → 8 | cpu-op-depth | 405.4 | 405.4 | 50.2 | 53.7 | 19.64 | 0.763 | 0.741–0.804 | +4.70% | 6/6 |
| 32 → 8 | cpu-op-conv | 437.9 | 437.9 | 52.1 | 57.5 | 18.70 | 0.809 | 0.790–0.835 | +2.20% | 3/6 |
| 32 → 8 | cpu-op-rms | 434.0 | 434.0 | 51.6 | 57.3 | 18.99 | 0.816 | 0.787–0.856 | -1.39% | 3/6 |
| 32 → 8 | cpu-op-depth+conv | 413.0 | 413.0 | 49.7 | 54.7 | 19.76 | 0.771 | 0.746–0.804 | +4.95% | 6/6 |
| 32 → 8 | cpu-op-depth+conv+rms | 389.0 | 389.0 | 49.4 | 52.5 | 20.02 | 0.743 | 0.722–0.771 | +8.49% | 6/6 |
| 32 → 64 | cpu | 439.7 | 439.7 | 51.2 | 57.1 | 19.20 | 3.720 | 3.708–3.751 | — | — |
| 32 → 64 | cpu-op-depth | 392.0 | 392.0 | 50.2 | 56.9 | 19.50 | 3.627 | 3.579–3.668 | +2.76% | 6/6 |
| 32 → 64 | cpu-op-conv | 432.6 | 432.6 | 50.9 | 58.5 | 19.28 | 3.700 | 3.651–3.869 | +1.21% | 4/6 |
| 32 → 64 | cpu-op-rms | 420.7 | 420.7 | 50.8 | 56.0 | 19.42 | 3.672 | 3.640–3.804 | +1.60% | 5/6 |
| 32 → 64 | cpu-op-depth+conv | 418.1 | 418.1 | 49.7 | 55.5 | 19.78 | 3.598 | 3.566–3.719 | +3.58% | 5/6 |
| 32 → 64 | cpu-op-depth+conv+rms | 396.3 | 396.3 | 49.5 | 55.2 | 19.91 | 3.563 | 3.537–3.675 | +4.56% | 6/6 |
| 256 → 8 | cpu | 1853.0 | 1853.0 | 53.2 | 60.2 | 18.40 | 2.234 | 2.134–2.404 | — | — |
| 256 → 8 | cpu-op-depth | 1534.5 | 1534.5 | 52.3 | 58.9 | 18.66 | 1.913 | 1.900–1.966 | +13.83% | 6/6 |
| 256 → 8 | cpu-op-conv | 1779.2 | 1779.2 | 52.5 | 59.3 | 18.64 | 2.155 | 2.114–2.372 | +4.18% | 4/6 |
| 256 → 8 | cpu-op-rms | 1651.3 | 1651.3 | 53.1 | 59.9 | 18.42 | 2.028 | 2.009–2.076 | +9.52% | 6/6 |
| 256 → 8 | cpu-op-depth+conv | 1630.0 | 1630.0 | 52.0 | 59.3 | 18.85 | 2.013 | 1.873–2.169 | +11.50% | 6/6 |
| 256 → 8 | cpu-op-depth+conv+rms | 1493.9 | 1493.9 | 51.7 | 57.6 | 19.00 | 1.878 | 1.770–2.163 | +16.46% | 5/6 |
| 256 → 64 | cpu | 1747.5 | 1747.5 | 52.8 | 60.5 | 18.33 | 5.195 | 5.111–5.290 | — | — |
| 256 → 64 | cpu-op-depth | 1541.4 | 1541.4 | 51.9 | 59.4 | 18.87 | 4.914 | 4.831–5.044 | +5.20% | 6/6 |
| 256 → 64 | cpu-op-conv | 1719.6 | 1719.6 | 52.5 | 58.4 | 18.72 | 5.077 | 5.060–5.113 | +2.30% | 6/6 |
| 256 → 64 | cpu-op-rms | 1640.6 | 1640.6 | 52.6 | 59.1 | 18.61 | 5.051 | 4.981–5.061 | +2.66% | 6/6 |
| 256 → 64 | cpu-op-depth+conv | 1517.4 | 1517.4 | 51.5 | 57.8 | 19.06 | 4.821 | 4.794–4.997 | +6.38% | 6/6 |
| 256 → 64 | cpu-op-depth+conv+rms | 1404.1 | 1404.1 | 51.4 | 58.5 | 18.97 | 4.727 | 4.672–4.822 | +8.51% | 6/6 |
| 1024 → 8 | cpu | 7173.4 | 7173.4 | 57.4 | 66.7 | 16.94 | 7.587 | 7.416–7.902 | — | — |
| 1024 → 8 | cpu-op-depth | 6369.5 | 6369.5 | 57.0 | 66.4 | 16.91 | 6.787 | 6.550–7.680 | +9.90% | 6/6 |
| 1024 → 8 | cpu-op-conv | 7327.1 | 7327.1 | 58.0 | 65.8 | 16.85 | 7.752 | 7.594–8.393 | -1.64% | 2/6 |
| 1024 → 8 | cpu-op-rms | 6823.6 | 6823.6 | 57.3 | 66.1 | 16.98 | 7.237 | 7.078–9.267 | +4.61% | 5/6 |
| 1024 → 8 | cpu-op-depth+conv | 6080.4 | 6080.4 | 56.3 | 63.7 | 17.34 | 6.487 | 6.455–6.703 | +13.40% | 6/6 |
| 1024 → 8 | cpu-op-depth+conv+rms | 5640.0 | 5640.0 | 56.2 | 63.4 | 17.44 | 6.050 | 5.957–6.118 | +19.70% | 6/6 |
| 1024 → 64 | cpu | 7234.4 | 7234.4 | 57.6 | 65.3 | 17.01 | 10.948 | 10.843–11.527 | — | — |
| 1024 → 64 | cpu-op-depth | 6254.9 | 6254.9 | 56.3 | 63.5 | 17.37 | 9.949 | 9.674–10.014 | +10.96% | 6/6 |
| 1024 → 64 | cpu-op-conv | 7407.9 | 7407.9 | 56.9 | 64.8 | 17.22 | 11.067 | 10.574–11.640 | +0.04% | 3/6 |
| 1024 → 64 | cpu-op-rms | 6893.6 | 6893.6 | 57.2 | 64.7 | 17.08 | 10.531 | 10.275–11.173 | +4.61% | 5/6 |
| 1024 → 64 | cpu-op-depth+conv | 6258.4 | 6258.4 | 56.1 | 63.1 | 17.51 | 9.925 | 9.604–10.190 | +9.24% | 6/6 |
| 1024 → 64 | cpu-op-depth+conv+rms | 5742.6 | 5742.6 | 55.8 | 63.5 | 17.45 | 9.408 | 9.124–9.741 | +15.60% | 6/6 |
