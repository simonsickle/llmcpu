# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Records rearranges four six-bit Q4_K fields into three bytes in a separate RAM copy for generation. The original prompt mapping stays intact.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

The cpu-op-records server allocated 8.87 GiB of additional RAM at startup and filled its decode copy in 0.817 seconds.

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 457.0 | 457.0 | 50.5 | 55.4 | 19.53 | 1.220 | 1.209–1.294 | — | — |
| 32 → 16 | cpu-op-records | 434.2 | 434.2 | 49.9 | 54.6 | 19.62 | 1.202 | 1.172–1.278 | +2.57% | 7/8 |
| 32 → 96 | cpu | 417.9 | 417.9 | 50.9 | 57.6 | 19.26 | 5.367 | 5.319–5.411 | — | — |
| 32 → 96 | cpu-op-records | 414.9 | 414.9 | 50.3 | 57.5 | 19.53 | 5.287 | 5.261–5.442 | +1.46% | 7/8 |
| 256 → 16 | cpu | 1744.1 | 1744.1 | 52.6 | 68.8 | 18.38 | 2.557 | 2.543–2.817 | — | — |
| 256 → 16 | cpu-op-records | 1739.3 | 1739.3 | 52.0 | 61.9 | 18.86 | 2.535 | 2.527–2.590 | +1.10% | 6/8 |
| 256 → 96 | cpu | 1780.2 | 1780.2 | 52.8 | 60.2 | 18.51 | 6.901 | 6.830–7.426 | — | — |
| 256 → 96 | cpu-op-records | 1773.2 | 1773.2 | 52.1 | 59.1 | 18.78 | 6.829 | 6.769–7.345 | +0.95% | 6/8 |

## qwen38

The cpu-op-records server allocated 10.58 GiB of additional RAM at startup and filled its decode copy in 0.990 seconds.

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 686.3 | 686.3 | 202.4 | 218.1 | 4.91 | 3.749 | 3.690–4.021 | — | — |
| 32 → 16 | cpu-op-records | 728.8 | 728.8 | 198.2 | 213.8 | 5.02 | 3.709 | 3.686–4.913 | +0.66% | 4/8 |
| 32 → 96 | cpu | 711.2 | 711.2 | 201.0 | 217.5 | 4.94 | 19.958 | 19.832–20.684 | — | — |
| 32 → 96 | cpu-op-records | 712.3 | 712.3 | 198.4 | 213.8 | 5.00 | 19.727 | 19.603–20.181 | +1.06% | 6/8 |
| 256 → 16 | cpu | 4373.5 | 4373.5 | 202.8 | 221.6 | 4.89 | 7.447 | 7.367–9.267 | — | — |
| 256 → 16 | cpu-op-records | 4966.5 | 4966.5 | 199.8 | 218.5 | 4.98 | 7.976 | 7.378–8.551 | -3.79% | 2/8 |
| 256 → 96 | cpu | 4681.8 | 4681.8 | 202.9 | 219.2 | 4.89 | 24.235 | 23.784–24.923 | — | — |
| 256 → 96 | cpu-op-records | 4403.9 | 4403.9 | 200.7 | 217.5 | 4.94 | 23.686 | 23.427–25.656 | +1.94% | 6/8 |

## qwen4

The cpu-op-records server allocated 16.88 GiB of additional RAM at startup and filled its decode copy in 1.928 seconds.

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 257.2 | 257.2 | 44.9 | 50.5 | 21.87 | 0.942 | 0.923–1.021 | — | — |
| 32 → 16 | cpu-op-records | 247.3 | 247.3 | 44.9 | 51.7 | 21.80 | 0.936 | 0.915–0.950 | +0.89% | 4/8 |
| 32 → 96 | cpu | 254.4 | 254.4 | 45.0 | 51.3 | 21.74 | 4.643 | 4.576–4.854 | — | — |
| 32 → 96 | cpu-op-records | 243.2 | 243.2 | 44.8 | 50.8 | 21.80 | 4.613 | 4.530–4.706 | +0.67% | 6/8 |
| 256 → 16 | cpu | 1156.0 | 1156.0 | 45.4 | 51.9 | 21.56 | 1.860 | 1.820–1.894 | — | — |
| 256 → 16 | cpu-op-records | 1172.1 | 1172.1 | 45.2 | 49.4 | 21.93 | 1.864 | 1.849–2.032 | -0.63% | 3/8 |
| 256 → 96 | cpu | 1159.0 | 1159.0 | 45.7 | 52.0 | 21.37 | 5.598 | 5.523–5.889 | — | — |
| 256 → 96 | cpu-op-records | 1169.9 | 1169.9 | 45.3 | 51.2 | 21.75 | 5.546 | 5.507–5.864 | +0.54% | 6/8 |
