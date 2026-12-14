# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Depth computes the weighted combination of prior Inkling states without copying them. Conv accumulates four successive convolution inputs in registers. RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares. Rank combines the gate with both 64-wide projections. Short uses the same fused projections and omits zero low bits from eligible weights during decode.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 423.3 | 423.3 | 50.8 | 59.5 | 18.88 | 0.801 | 0.769–0.882 | — | — |
| 32 → 8 | cpu-op-depth+conv+rms | 394.8 | 394.8 | 49.0 | 53.7 | 19.96 | 0.744 | 0.725–0.782 | +7.42% | 7/8 |
| 32 → 8 | cpu-op-depth+conv+rms+rank | 377.4 | 377.4 | 48.7 | 54.1 | 20.08 | 0.729 | 0.714–0.788 | +9.60% | 7/8 |
| 32 → 8 | cpu-op-depth+conv+rms+short | 404.9 | 404.9 | 48.1 | 52.1 | 20.51 | 0.749 | 0.708–0.794 | +6.45% | 7/8 |
| 32 → 64 | cpu | 423.2 | 423.2 | 50.8 | 56.6 | 19.33 | 3.701 | 3.665–3.752 | — | — |
| 32 → 64 | cpu-op-depth+conv+rms | 386.9 | 386.9 | 49.6 | 57.7 | 19.56 | 3.608 | 3.540–3.769 | +2.54% | 6/8 |
| 32 → 64 | cpu-op-depth+conv+rms+rank | 373.1 | 373.1 | 48.8 | 55.7 | 20.10 | 3.505 | 3.471–3.630 | +4.98% | 8/8 |
| 32 → 64 | cpu-op-depth+conv+rms+short | 373.0 | 373.0 | 48.1 | 54.5 | 20.39 | 3.465 | 3.439–3.575 | +6.10% | 8/8 |
| 256 → 8 | cpu | 1780.5 | 1780.5 | 52.8 | 60.9 | 18.35 | 2.169 | 2.099–2.351 | — | — |
| 256 → 8 | cpu-op-depth+conv+rms | 1428.1 | 1428.1 | 51.2 | 58.2 | 18.91 | 1.799 | 1.760–2.386 | +16.79% | 7/8 |
| 256 → 8 | cpu-op-depth+conv+rms+rank | 1358.0 | 1358.0 | 51.4 | 58.3 | 18.92 | 1.732 | 1.713–1.880 | +19.62% | 8/8 |
| 256 → 8 | cpu-op-depth+conv+rms+short | 1382.4 | 1382.4 | 50.2 | 57.5 | 19.39 | 1.797 | 1.724–2.037 | +17.33% | 8/8 |
| 256 → 64 | cpu | 1767.0 | 1767.0 | 52.8 | 60.2 | 18.49 | 5.177 | 5.103–5.376 | — | — |
| 256 → 64 | cpu-op-depth+conv+rms | 1413.7 | 1413.7 | 51.3 | 58.6 | 19.02 | 4.742 | 4.671–4.977 | +7.93% | 8/8 |
| 256 → 64 | cpu-op-depth+conv+rms+rank | 1366.1 | 1366.1 | 50.7 | 58.7 | 19.14 | 4.653 | 4.627–4.779 | +10.46% | 8/8 |
| 256 → 64 | cpu-op-depth+conv+rms+short | 1388.8 | 1388.8 | 50.1 | 56.9 | 19.60 | 4.630 | 4.582–4.744 | +10.56% | 8/8 |
| 1024 → 8 | cpu | 7247.5 | 7247.5 | 57.6 | 66.5 | 16.87 | 7.666 | 7.442–7.802 | — | — |
| 1024 → 8 | cpu-op-depth+conv+rms | 5589.9 | 5589.9 | 55.4 | 64.0 | 17.48 | 5.996 | 5.955–6.165 | +21.13% | 8/8 |
| 1024 → 8 | cpu-op-depth+conv+rms+rank | 5610.2 | 5610.2 | 55.1 | 62.4 | 17.76 | 6.008 | 5.876–6.072 | +22.27% | 8/8 |
| 1024 → 8 | cpu-op-depth+conv+rms+short | 5665.1 | 5665.1 | 54.2 | 62.6 | 17.92 | 6.059 | 5.867–6.117 | +21.42% | 8/8 |
| 1024 → 64 | cpu | 7219.1 | 7219.1 | 57.4 | 65.8 | 16.94 | 10.941 | 10.758–11.214 | — | — |
| 1024 → 64 | cpu-op-depth+conv+rms | 5666.5 | 5666.5 | 55.6 | 63.0 | 17.68 | 9.239 | 9.104–9.360 | +15.37% | 8/8 |
| 1024 → 64 | cpu-op-depth+conv+rms+rank | 5564.6 | 5564.6 | 55.0 | 62.5 | 17.70 | 9.126 | 8.951–9.395 | +16.54% | 8/8 |
| 1024 → 64 | cpu-op-depth+conv+rms+short | 5517.7 | 5517.7 | 54.3 | 61.9 | 17.96 | 9.046 | 8.943–9.195 | +17.05% | 8/8 |
