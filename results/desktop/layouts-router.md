# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Depth computes the weighted combination of prior Inkling states without copying them. Conv accumulates four successive convolution inputs in registers. RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares. Short uses the same fused projections and omits zero low bits from eligible weights during decode. Router takes the minimum of eight independent maxima, selects every score at or above it, and uses the original full sort if any winning order is ambiguous. Delta combines a recurrent state update with the next token’s key projection. The order of the individual FP32 dot products stays fixed.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 32 | cpu | 429.6 | 429.6 | 50.9 | 58.8 | 19.21 | 2.038 | 2.021–2.099 | — | — |
| 32 → 32 | cpu-op-router | 429.9 | 429.9 | 50.8 | 55.5 | 19.43 | 2.030 | 2.004–2.144 | +0.52% | 5/8 |
| 32 → 32 | cpu-op-depth+conv+rms+short | 399.0 | 399.0 | 48.3 | 55.1 | 20.35 | 1.935 | 1.880–1.994 | +6.02% | 8/8 |
| 32 → 32 | cpu-op-depth+conv+rms+short+router | 386.5 | 386.5 | 48.0 | 55.5 | 20.30 | 1.918 | 1.887–1.998 | +5.85% | 8/8 |
| 512 → 32 | cpu | 3482.0 | 3482.0 | 54.3 | 63.5 | 17.94 | 5.218 | 5.088–5.667 | — | — |
| 512 → 32 | cpu-op-router | 3432.6 | 3432.6 | 54.2 | 62.2 | 18.04 | 5.180 | 5.088–5.342 | +0.72% | 6/8 |
| 512 → 32 | cpu-op-depth+conv+rms+short | 2657.9 | 2657.9 | 51.9 | 59.4 | 18.71 | 4.302 | 4.236–4.396 | +16.90% | 8/8 |
| 512 → 32 | cpu-op-depth+conv+rms+short+router | 2735.4 | 2735.4 | 51.5 | 59.3 | 19.01 | 4.410 | 4.259–4.571 | +16.62% | 8/8 |

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 32 | cpu | 251.9 | 251.9 | 45.1 | 51.9 | 21.63 | 1.680 | 1.643–1.795 | — | — |
| 32 → 32 | cpu-op-router | 247.9 | 247.9 | 44.7 | 51.5 | 21.86 | 1.664 | 1.631–1.776 | +1.40% | 5/8 |
| 32 → 32 | cpu-op-rms+delta | 239.3 | 239.3 | 45.2 | 52.5 | 21.56 | 1.680 | 1.664–1.740 | +0.53% | 5/8 |
| 32 → 32 | cpu-op-rms+delta+router | 236.2 | 236.2 | 44.9 | 53.2 | 21.33 | 1.693 | 1.624–1.747 | +0.57% | 4/8 |
| 512 → 32 | cpu | 2216.5 | 2216.5 | 46.1 | 52.8 | 21.27 | 3.676 | 3.638–3.774 | — | — |
| 512 → 32 | cpu-op-router | 2208.4 | 2208.4 | 45.9 | 53.5 | 21.37 | 3.660 | 3.646–4.005 | -0.10% | 3/8 |
| 512 → 32 | cpu-op-rms+delta | 2012.6 | 2012.6 | 45.9 | 51.6 | 21.28 | 3.470 | 3.431–3.599 | +5.75% | 8/8 |
| 512 → 32 | cpu-op-rms+delta+router | 2038.7 | 2038.7 | 45.7 | 51.5 | 21.42 | 3.507 | 3.438–3.530 | +5.04% | 8/8 |
