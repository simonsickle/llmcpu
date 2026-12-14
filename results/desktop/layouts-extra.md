# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Upper omits the zero low halves of eligible FP32 weights and restores them before arithmetic. Palette and palette5 store Q8_0 and Q5_0 experts with reversible lookup tables. Palettes includes both. Compact adds upper to palette. Compact-all adds upper to both. BF12 stores BF16 high bytes with reversible lookup tables. Q8x8 groups eight rows of Q8_0 coefficients and scales for vectorized dot products.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 442.2 | 442.2 | 50.9 | 57.1 | 19.18 | 1.223 | 1.206–1.262 | — | — |
| 32 → 16 | cpu-palette5 | 433.2 | 433.2 | 51.2 | 56.7 | 19.27 | 1.217 | 1.191–1.308 | +0.68% | 5/8 |
| 32 → 16 | cpu-palettes | 452.6 | 452.6 | 49.9 | 56.7 | 19.61 | 1.217 | 1.197–1.286 | -0.14% | 3/8 |
| 32 → 16 | cpu-compact-all | 443.2 | 443.2 | 49.5 | 55.2 | 19.84 | 1.200 | 1.171–1.280 | +1.44% | 6/8 |
| 32 → 128 | cpu | 438.6 | 438.6 | 51.5 | 57.9 | 19.00 | 7.126 | 7.011–7.314 | — | — |
| 32 → 128 | cpu-palette5 | 431.5 | 431.5 | 51.8 | 58.0 | 18.96 | 7.130 | 7.109–7.333 | -0.43% | 3/8 |
| 32 → 128 | cpu-palettes | 421.7 | 421.7 | 50.7 | 57.0 | 19.36 | 6.985 | 6.935–7.156 | +1.72% | 6/8 |
| 32 → 128 | cpu-compact-all | 446.2 | 446.2 | 49.8 | 56.9 | 19.69 | 6.896 | 6.830–7.087 | +3.06% | 8/8 |
| 512 → 16 | cpu | 3572.0 | 3572.0 | 54.4 | 62.1 | 17.87 | 4.422 | 4.325–4.587 | — | — |
| 512 → 16 | cpu-palette5 | 3546.1 | 3546.1 | 54.6 | 61.6 | 17.91 | 4.389 | 4.326–4.655 | +0.73% | 4/8 |
| 512 → 16 | cpu-palettes | 3575.0 | 3575.0 | 53.5 | 60.9 | 18.26 | 4.409 | 4.300–4.569 | -0.00% | 4/8 |
| 512 → 16 | cpu-compact-all | 3544.3 | 3544.3 | 52.8 | 60.9 | 18.12 | 4.398 | 4.281–4.538 | +0.81% | 5/8 |
| 512 → 128 | cpu | 3558.1 | 3558.1 | 54.5 | 62.5 | 17.87 | 10.663 | 10.547–10.789 | — | — |
| 512 → 128 | cpu-palette5 | 3603.1 | 3603.1 | 54.7 | 62.2 | 17.91 | 10.737 | 10.505–11.401 | -0.90% | 1/8 |
| 512 → 128 | cpu-palettes | 3688.7 | 3688.7 | 53.7 | 61.3 | 18.20 | 10.661 | 10.382–11.314 | +0.21% | 5/8 |
| 512 → 128 | cpu-compact-all | 3561.7 | 3561.7 | 52.6 | 60.2 | 18.46 | 10.525 | 10.241–11.336 | +1.33% | 5/8 |

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 269.7 | 269.7 | 45.2 | 52.6 | 21.38 | 0.969 | 0.929–1.005 | — | — |
| 32 → 16 | cpu-bf12 | 270.5 | 270.5 | 44.1 | 49.0 | 22.35 | 0.941 | 0.928–1.007 | +2.16% | 6/8 |
| 32 → 16 | cpu-q8x8 | 266.7 | 266.7 | 45.9 | 52.3 | 21.32 | 0.977 | 0.935–1.083 | -0.26% | 4/8 |
| 32 → 16 | cpu-bf12-q8x8 | 262.7 | 262.7 | 44.8 | 49.5 | 22.15 | 0.942 | 0.922–0.995 | +2.48% | 7/8 |
| 32 → 128 | cpu | 252.9 | 252.9 | 45.1 | 51.3 | 21.84 | 6.096 | 6.041–6.292 | — | — |
| 32 → 128 | cpu-bf12 | 256.0 | 256.0 | 44.2 | 50.0 | 22.25 | 5.966 | 5.952–6.195 | +1.83% | 8/8 |
| 32 → 128 | cpu-q8x8 | 255.5 | 255.5 | 45.6 | 51.5 | 21.58 | 6.150 | 6.112–6.375 | -1.22% | 2/8 |
| 32 → 128 | cpu-bf12-q8x8 | 256.2 | 256.2 | 44.7 | 50.5 | 22.03 | 6.026 | 5.988–6.207 | +0.82% | 7/8 |
| 512 → 16 | cpu | 2331.3 | 2331.3 | 45.9 | 52.9 | 21.29 | 3.043 | 3.017–3.110 | — | — |
| 512 → 16 | cpu-bf12 | 2323.1 | 2323.1 | 45.1 | 52.4 | 21.68 | 3.012 | 2.975–3.045 | +1.17% | 7/8 |
| 512 → 16 | cpu-q8x8 | 2283.0 | 2283.0 | 46.3 | 52.2 | 21.24 | 2.996 | 2.938–3.073 | +1.20% | 8/8 |
| 512 → 16 | cpu-bf12-q8x8 | 2337.8 | 2337.8 | 45.6 | 50.8 | 21.62 | 3.028 | 2.972–3.301 | +0.17% | 5/8 |
| 512 → 128 | cpu | 2349.2 | 2349.2 | 46.2 | 53.2 | 21.04 | 8.391 | 8.274–8.549 | — | — |
| 512 → 128 | cpu-bf12 | 2360.7 | 2360.7 | 45.3 | 52.9 | 21.36 | 8.391 | 8.127–8.551 | +1.41% | 5/8 |
| 512 → 128 | cpu-q8x8 | 2342.7 | 2342.7 | 46.6 | 54.5 | 20.83 | 8.433 | 8.329–8.979 | -0.58% | 2/8 |
| 512 → 128 | cpu-bf12-q8x8 | 2338.8 | 2338.8 | 45.7 | 51.4 | 21.29 | 8.317 | 8.176–8.437 | +1.28% | 6/8 |
