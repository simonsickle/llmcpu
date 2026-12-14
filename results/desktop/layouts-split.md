# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Records rearranges four six-bit Q4_K fields into three bytes in a separate RAM copy for generation. The original prompt mapping stays intact. Split pairs nibbles from two Q4_K rows at one input coordinate. A full-byte dot minus the low-nibble dot recovers the other row. Its decode copy includes the same compact scale records.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

The cpu-op-records server allocated 8.87 GiB of additional RAM at startup and filled its decode copy in 0.876 seconds.

The cpu-op-split server allocated 8.87 GiB of additional RAM at startup and filled its decode copy in 0.836 seconds.

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 436.1 | 436.1 | 51.0 | 57.4 | 19.24 | 3.714 | 3.679–3.992 | — | — |
| 32 → 64 | cpu-op-records | 420.7 | 420.7 | 50.4 | 58.0 | 19.17 | 3.702 | 3.656–3.824 | +1.25% | 4/6 |
| 32 → 64 | cpu-op-split | 436.9 | 436.9 | 50.4 | 56.6 | 19.39 | 3.690 | 3.661–3.771 | +1.13% | 4/6 |
| 256 → 64 | cpu | 1794.5 | 1794.5 | 53.0 | 58.8 | 18.48 | 5.263 | 5.138–5.348 | — | — |
| 256 → 64 | cpu-op-records | 1776.0 | 1776.0 | 52.2 | 59.7 | 18.70 | 5.146 | 5.099–5.361 | +2.42% | 4/6 |
| 256 → 64 | cpu-op-split | 1923.5 | 1923.5 | 52.4 | 59.2 | 18.76 | 5.278 | 5.152–5.313 | -0.19% | 3/6 |

## qwen38

The cpu-op-records server allocated 10.58 GiB of additional RAM at startup and filled its decode copy in 1.010 seconds.

The cpu-op-split server allocated 10.58 GiB of additional RAM at startup and filled its decode copy in 0.926 seconds.

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 48 | cpu | 699.5 | 699.5 | 203.0 | 214.5 | 4.90 | 10.300 | 10.235–10.358 | — | — |
| 32 → 48 | cpu-op-records | 691.3 | 691.3 | 199.3 | 209.9 | 4.98 | 10.118 | 10.074–10.167 | +1.81% | 6/6 |
| 32 → 48 | cpu-op-split | 686.7 | 686.7 | 203.6 | 217.6 | 4.88 | 10.320 | 10.279–10.367 | -0.15% | 2/6 |
| 256 → 48 | cpu | 4367.8 | 4367.8 | 203.7 | 218.0 | 4.88 | 14.001 | 13.981–14.609 | — | — |
| 256 → 48 | cpu-op-records | 4406.6 | 4406.6 | 200.3 | 215.7 | 4.95 | 13.936 | 13.844–14.059 | +0.92% | 6/6 |
| 256 → 48 | cpu-op-split | 4850.0 | 4850.0 | 204.6 | 219.7 | 4.85 | 14.548 | 14.140–14.994 | -2.23% | 0/6 |

## qwen4

The cpu-op-records server allocated 16.88 GiB of additional RAM at startup and filled its decode copy in 1.760 seconds.

The cpu-op-split server allocated 16.88 GiB of additional RAM at startup and filled its decode copy in 2.173 seconds.

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 271.7 | 271.7 | 45.0 | 50.6 | 21.75 | 3.168 | 3.127–3.370 | — | — |
| 32 → 64 | cpu-op-records | 244.3 | 244.3 | 44.8 | 51.4 | 21.87 | 3.140 | 3.104–3.221 | +1.29% | 4/6 |
| 32 → 64 | cpu-op-split | 264.0 | 264.0 | 44.9 | 51.3 | 21.81 | 3.147 | 3.108–3.260 | +1.58% | 4/6 |
| 256 → 64 | cpu | 1171.2 | 1171.2 | 45.5 | 51.6 | 21.55 | 4.114 | 4.074–4.130 | — | — |
| 256 → 64 | cpu-op-records | 1167.9 | 1167.9 | 45.2 | 50.9 | 21.61 | 4.077 | 4.047–4.156 | +0.90% | 4/6 |
| 256 → 64 | cpu-op-split | 1173.6 | 1173.6 | 45.2 | 50.7 | 21.51 | 4.118 | 4.043–4.405 | -0.45% | 2/6 |
