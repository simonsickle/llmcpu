# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Ahead prefetches two weight lines 1,536 bytes ahead within each worker strip. Stream5 processes contiguous Q5_0 rows with one prepared activation and exact integer offsets. Stream8 applies the same sequential traversal to Q8_0 with an unsigned offset of 128.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 428.4 | 428.4 | 51.1 | 57.0 | 19.20 | 3.738 | 3.686–3.885 | — | — |
| 32 → 64 | cpu-op-stream5 | 427.1 | 427.1 | 51.1 | 57.1 | 19.21 | 3.713 | 3.661–3.820 | +0.63% | 5/8 |
| 32 → 64 | cpu-op-stream8 | 428.0 | 428.0 | 51.0 | 56.9 | 19.29 | 3.691 | 3.653–3.781 | +1.62% | 6/8 |
| 32 → 64 | cpu-op-stream5+stream8+ahead | 426.9 | 426.9 | 50.4 | 56.4 | 19.38 | 3.679 | 3.636–3.751 | +1.30% | 7/8 |
| 512 → 64 | cpu | 3476.7 | 3476.7 | 54.3 | 60.9 | 18.10 | 6.948 | 6.911–6.985 | — | — |
| 512 → 64 | cpu-op-stream5 | 3435.5 | 3435.5 | 54.2 | 60.0 | 18.22 | 6.901 | 6.842–6.971 | +0.91% | 6/8 |
| 512 → 64 | cpu-op-stream8 | 3412.0 | 3412.0 | 54.2 | 60.3 | 18.15 | 6.879 | 6.864–6.930 | +1.10% | 7/8 |
| 512 → 64 | cpu-op-stream5+stream8+ahead | 3412.6 | 3412.6 | 53.4 | 60.7 | 18.30 | 6.860 | 6.817–6.985 | +0.90% | 7/8 |

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 243.8 | 243.8 | 45.2 | 53.8 | 21.28 | 3.208 | 3.102–3.469 | — | — |
| 32 → 64 | cpu-op-stream8 | 242.5 | 242.5 | 45.1 | 52.2 | 21.58 | 3.173 | 3.111–3.363 | +1.16% | 4/6 |
| 32 → 64 | cpu-op-stream8+ahead | 242.4 | 242.4 | 43.9 | 49.8 | 22.19 | 3.088 | 3.033–3.184 | +4.09% | 6/6 |
| 512 → 64 | cpu | 2236.0 | 2236.0 | 46.0 | 52.3 | 21.27 | 5.229 | 5.131–5.384 | — | — |
| 512 → 64 | cpu-op-stream8 | 2220.2 | 2220.2 | 46.1 | 51.9 | 21.19 | 5.241 | 5.155–5.393 | -0.71% | 2/6 |
| 512 → 64 | cpu-op-stream8+ahead | 2256.9 | 2256.9 | 45.0 | 50.5 | 21.74 | 5.177 | 5.120–5.249 | +0.71% | 5/6 |
