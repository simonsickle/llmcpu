# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

KV widens each cached half-precision vector once for two or three query heads. The attention partitions and per-head FP32 reduction order stay fixed.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 → 96 | cpu | 3477.4 | 3477.4 | 54.4 | 62.1 | 17.89 | 8.802 | 8.693–9.153 | — | — |
| 512 → 96 | cpu-op-kv | 3529.2 | 3529.2 | 53.0 | 60.3 | 18.36 | 8.711 | 8.619–8.861 | +1.57% | 5/6 |
| 2048 → 96 | cpu | 15151.9 | 15151.9 | 59.2 | 67.2 | 16.49 | 20.875 | 20.723–21.234 | — | — |
| 2048 → 96 | cpu-op-kv | 15422.8 | 15422.8 | 56.1 | 64.0 | 17.39 | 20.852 | 20.202–22.925 | +0.82% | 3/6 |

## qwen38

All 4 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 → 96 | cpu | 8733.0 | 8733.0 | 204.6 | 220.7 | 4.86 | 28.257 | 28.140–28.679 | — | — |
| 512 → 96 | cpu-op-kv | 8800.0 | 8800.0 | 203.6 | 220.1 | 4.87 | 28.316 | 28.052–29.252 | -0.52% | 2/4 |
| 2048 → 96 | cpu | 36649.8 | 36649.8 | 210.9 | 226.8 | 4.70 | 56.871 | 56.236–57.532 | — | — |
| 2048 → 96 | cpu-op-kv | 36552.8 | 36552.8 | 205.2 | 221.8 | 4.83 | 56.260 | 55.692–57.451 | +0.78% | 4/4 |

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 → 96 | cpu | 2253.4 | 2253.4 | 45.9 | 52.1 | 21.31 | 6.758 | 6.651–6.985 | — | — |
| 512 → 96 | cpu-op-kv | 2157.9 | 2157.9 | 45.5 | 51.9 | 21.51 | 6.589 | 6.516–6.708 | +2.38% | 6/6 |
| 2048 → 96 | cpu | 9987.4 | 9987.4 | 49.5 | 56.4 | 19.74 | 14.802 | 14.719–15.012 | — | — |
| 2048 → 96 | cpu-op-kv | 9036.3 | 9036.3 | 47.6 | 54.1 | 20.48 | 13.676 | 13.431–13.877 | +7.50% | 6/6 |
