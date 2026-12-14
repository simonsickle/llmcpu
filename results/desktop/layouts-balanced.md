# Interleaved measurements of greedy vocabulary search

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

The CPU baseline computes every score. The screened variants share the same calibrated estimates and bounds. Balanced uses AVX2 to list candidates in ascending row order and splits the exact dot products evenly. Only the winning greedy tokens need to agree. No shadow checks run inside these measurements.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 431.9 | 431.9 | 51.2 | 58.2 | 19.06 | 3.731 | 3.681–3.828 | — | — |
| 32 → 64 | cpu-fit | 438.8 | 438.8 | 49.0 | 55.2 | 19.76 | 3.632 | 3.588–3.736 | +2.60% | 5/6 |
| 32 → 64 | cpu-fit-balanced | 428.8 | 428.8 | 49.2 | 55.3 | 19.87 | 3.626 | 3.554–3.634 | +4.18% | 6/6 |
| 512 → 64 | cpu | 3501.7 | 3501.7 | 54.7 | 62.1 | 17.95 | 7.032 | 6.915–8.111 | — | — |
| 512 → 64 | cpu-fit | 3439.3 | 3439.3 | 52.6 | 59.8 | 18.52 | 6.845 | 6.763–7.098 | +2.33% | 6/6 |
| 512 → 64 | cpu-fit-balanced | 3704.9 | 3704.9 | 53.1 | 60.6 | 18.32 | 7.181 | 6.940–7.331 | -0.78% | 3/6 |

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 252.5 | 252.5 | 45.2 | 52.4 | 21.51 | 3.181 | 3.113–3.419 | — | — |
| 32 → 64 | cpu-fit | 248.4 | 248.4 | 41.8 | 47.6 | 23.50 | 2.933 | 2.918–3.073 | +7.86% | 6/6 |
| 32 → 64 | cpu-fit-balanced | 255.2 | 255.2 | 42.0 | 50.1 | 23.05 | 2.993 | 2.894–3.168 | +6.96% | 6/6 |
| 512 → 64 | cpu | 2201.7 | 2201.7 | 46.0 | 52.6 | 21.20 | 5.173 | 5.128–5.482 | — | — |
| 512 → 64 | cpu-fit | 2211.3 | 2211.3 | 42.9 | 48.6 | 22.91 | 5.003 | 4.932–5.035 | +3.78% | 6/6 |
| 512 → 64 | cpu-fit-balanced | 2265.3 | 2265.3 | 42.8 | 50.0 | 22.73 | 5.068 | 4.903–5.207 | +2.95% | 4/6 |
