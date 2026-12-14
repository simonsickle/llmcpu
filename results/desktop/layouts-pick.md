# Interleaved measurements of greedy vocabulary search

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

The CPU baseline computes every score. The screened variants share the same calibrated estimates and bounds. Balanced uses AVX2 to list candidates in ascending row order and splits the exact dot products evenly. Only the winning greedy tokens need to agree. No shadow checks run inside these measurements. Prefetch adds a Q8_0 loop that issues memory hints two surviving rows in advance.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 32 | cpu | 259.1 | 259.1 | 45.0 | 52.6 | 21.72 | 1.691 | 1.643–1.787 | — | — |
| 32 → 32 | cpu-fit | 251.8 | 251.8 | 41.8 | 46.9 | 23.28 | 1.575 | 1.536–1.704 | +6.44% | 7/8 |
| 32 → 32 | cpu-fit-balanced | 247.5 | 247.5 | 41.7 | 49.2 | 23.27 | 1.578 | 1.558–1.732 | +5.42% | 8/8 |
| 32 → 32 | cpu-fit-prefetch | 246.6 | 246.6 | 41.7 | 47.7 | 23.60 | 1.561 | 1.526–1.803 | +6.60% | 7/8 |
| 32 → 128 | cpu | 246.1 | 246.1 | 45.1 | 51.5 | 21.79 | 6.083 | 6.038–6.240 | — | — |
| 32 → 128 | cpu-fit | 253.1 | 253.1 | 41.9 | 49.5 | 23.11 | 5.747 | 5.637–5.808 | +6.35% | 8/8 |
| 32 → 128 | cpu-fit-balanced | 249.6 | 249.6 | 41.9 | 47.9 | 23.27 | 5.709 | 5.614–5.865 | +6.54% | 8/8 |
| 32 → 128 | cpu-fit-prefetch | 249.0 | 249.0 | 41.8 | 48.1 | 23.38 | 5.682 | 5.603–6.192 | +6.25% | 8/8 |
| 512 → 32 | cpu | 2244.0 | 2244.0 | 46.2 | 55.7 | 20.92 | 3.766 | 3.670–3.952 | — | — |
| 512 → 32 | cpu-fit | 2263.1 | 2263.1 | 42.8 | 51.3 | 22.61 | 3.655 | 3.505–3.764 | +3.04% | 8/8 |
| 512 → 32 | cpu-fit-balanced | 2225.8 | 2225.8 | 42.7 | 50.3 | 22.84 | 3.582 | 3.533–3.917 | +4.69% | 6/8 |
| 512 → 32 | cpu-fit-prefetch | 2218.1 | 2218.1 | 42.5 | 49.1 | 22.93 | 3.579 | 3.516–3.672 | +4.96% | 8/8 |
| 512 → 128 | cpu | 2229.1 | 2229.1 | 46.0 | 53.1 | 21.25 | 8.207 | 8.147–8.493 | — | — |
| 512 → 128 | cpu-fit | 2213.3 | 2213.3 | 42.8 | 48.8 | 22.95 | 7.785 | 7.722–7.894 | +5.45% | 8/8 |
| 512 → 128 | cpu-fit-balanced | 2208.5 | 2208.5 | 42.8 | 48.5 | 22.88 | 7.842 | 7.709–7.914 | +5.28% | 8/8 |
| 512 → 128 | cpu-fit-prefetch | 2259.2 | 2259.2 | 42.7 | 49.3 | 22.93 | 7.831 | 7.724–7.964 | +4.58% | 8/8 |
