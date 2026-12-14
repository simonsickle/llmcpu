# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Cores labels give workers per Q4_K expert followed by workers per Q5/Q8 expert. Zero keeps the reference schedule for that format.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 445.5 | 445.5 | 50.8 | 55.1 | 19.50 | 1.217 | 1.201–1.350 | — | — |
| 32 → 16 | cpu-cores-1x0 | 439.8 | 439.8 | 50.8 | 56.6 | 19.31 | 1.211 | 1.195–1.256 | +1.09% | 5/8 |
| 32 → 16 | cpu-cores-0x1 | 460.5 | 460.5 | 50.5 | 56.1 | 19.40 | 1.239 | 1.188–1.264 | -1.08% | 3/8 |
| 32 → 16 | cpu-cores-1x1 | 446.5 | 446.5 | 50.3 | 55.9 | 19.54 | 1.220 | 1.177–1.304 | +1.68% | 5/8 |
| 32 → 96 | cpu | 430.0 | 430.0 | 51.2 | 57.3 | 19.25 | 5.376 | 5.341–5.434 | — | — |
| 32 → 96 | cpu-cores-1x0 | 426.4 | 426.4 | 51.1 | 57.6 | 19.18 | 5.384 | 5.346–5.443 | -0.23% | 3/8 |
| 32 → 96 | cpu-cores-0x1 | 425.5 | 425.5 | 50.9 | 57.0 | 19.27 | 5.357 | 5.307–5.453 | +0.11% | 4/8 |
| 32 → 96 | cpu-cores-1x1 | 433.1 | 433.1 | 50.9 | 57.1 | 19.30 | 5.362 | 5.323–5.545 | +0.00% | 4/8 |
| 256 → 16 | cpu | 1773.7 | 1773.7 | 53.1 | 60.5 | 18.43 | 2.592 | 2.560–2.727 | — | — |
| 256 → 16 | cpu-cores-1x0 | 1794.4 | 1794.4 | 53.2 | 60.9 | 18.48 | 2.598 | 2.539–2.769 | -1.02% | 1/8 |
| 256 → 16 | cpu-cores-0x1 | 1756.7 | 1756.7 | 53.0 | 60.3 | 18.48 | 2.573 | 2.551–2.847 | +0.42% | 5/8 |
| 256 → 16 | cpu-cores-1x1 | 1820.2 | 1820.2 | 53.2 | 62.7 | 18.44 | 2.644 | 2.554–2.884 | +0.04% | 4/8 |
| 256 → 96 | cpu | 1790.7 | 1790.7 | 53.0 | 60.2 | 18.42 | 6.939 | 6.898–7.091 | — | — |
| 256 → 96 | cpu-cores-1x0 | 1824.2 | 1824.2 | 53.0 | 60.1 | 18.45 | 7.038 | 6.848–7.303 | -1.20% | 3/8 |
| 256 → 96 | cpu-cores-0x1 | 1759.7 | 1759.7 | 53.0 | 61.4 | 18.32 | 6.966 | 6.846–7.185 | -0.21% | 3/8 |
| 256 → 96 | cpu-cores-1x1 | 1767.0 | 1767.0 | 52.8 | 59.9 | 18.63 | 6.849 | 6.805–7.445 | +1.33% | 5/8 |

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 246.8 | 246.8 | 44.9 | 50.4 | 21.86 | 0.932 | 0.922–1.113 | — | — |
| 32 → 16 | cpu-cores-1x0 | 241.7 | 241.7 | 44.5 | 48.4 | 22.25 | 0.917 | 0.904–1.000 | +2.51% | 7/8 |
| 32 → 16 | cpu-cores-2x0 | 243.7 | 243.7 | 44.7 | 51.0 | 21.87 | 0.938 | 0.903–0.990 | +0.72% | 4/8 |
| 32 → 16 | cpu-cores-4x0 | 243.6 | 243.6 | 44.7 | 49.4 | 22.12 | 0.920 | 0.906–0.976 | +2.23% | 7/8 |
| 32 → 96 | cpu | 243.6 | 243.6 | 44.9 | 50.9 | 21.87 | 4.583 | 4.549–4.846 | — | — |
| 32 → 96 | cpu-cores-1x0 | 245.7 | 245.7 | 44.6 | 50.3 | 21.95 | 4.582 | 4.543–4.752 | +0.39% | 5/8 |
| 32 → 96 | cpu-cores-2x0 | 240.4 | 240.4 | 44.7 | 52.0 | 21.65 | 4.638 | 4.528–4.734 | +0.35% | 5/8 |
| 32 → 96 | cpu-cores-4x0 | 244.9 | 244.9 | 44.8 | 50.5 | 21.98 | 4.576 | 4.537–4.697 | +0.85% | 6/8 |
| 256 → 16 | cpu | 1171.0 | 1171.0 | 45.4 | 52.2 | 21.64 | 1.943 | 1.848–2.712 | — | — |
| 256 → 16 | cpu-cores-1x0 | 1188.7 | 1188.7 | 45.1 | 51.1 | 21.89 | 1.899 | 1.840–2.045 | +2.54% | 6/8 |
| 256 → 16 | cpu-cores-2x0 | 1183.5 | 1183.5 | 45.2 | 50.2 | 21.73 | 1.864 | 1.839–2.046 | +1.92% | 5/8 |
| 256 → 16 | cpu-cores-4x0 | 1171.9 | 1171.9 | 45.3 | 52.8 | 21.41 | 1.889 | 1.859–2.017 | -0.02% | 3/8 |
| 256 → 96 | cpu | 1144.8 | 1144.8 | 45.5 | 52.0 | 21.46 | 5.596 | 5.513–5.887 | — | — |
| 256 → 96 | cpu-cores-1x0 | 1170.7 | 1170.7 | 45.3 | 51.8 | 21.52 | 5.585 | 5.486–5.633 | +0.15% | 5/8 |
| 256 → 96 | cpu-cores-2x0 | 1160.7 | 1160.7 | 45.2 | 52.0 | 21.39 | 5.602 | 5.509–5.843 | -0.13% | 4/8 |
| 256 → 96 | cpu-cores-4x0 | 1165.3 | 1165.3 | 45.2 | 50.5 | 21.67 | 5.551 | 5.510–5.635 | +0.85% | 6/8 |
