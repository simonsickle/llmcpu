# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares. Delta combines a recurrent state update with the next token’s key projection. The order of the individual FP32 dot products stays fixed.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen38

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 685.9 | 685.9 | 201.1 | 210.8 | 4.95 | 2.107 | 2.082–2.400 | — | — |
| 32 → 8 | cpu-op-delta | 682.9 | 682.9 | 201.4 | 214.0 | 4.92 | 2.103 | 2.080–2.308 | +1.06% | 5/8 |
| 32 → 8 | cpu-op-rms | 679.4 | 679.4 | 201.8 | 212.4 | 4.94 | 2.104 | 2.075–2.474 | +1.00% | 5/8 |
| 32 → 8 | cpu-op-rms+delta | 680.8 | 680.8 | 201.1 | 207.2 | 4.94 | 2.097 | 2.075–2.402 | +0.06% | 4/8 |
| 256 → 8 | cpu | 4420.2 | 4420.2 | 203.8 | 218.3 | 4.85 | 5.854 | 5.778–6.043 | — | — |
| 256 → 8 | cpu-op-delta | 4429.9 | 4429.9 | 203.7 | 216.1 | 4.86 | 5.875 | 5.734–6.244 | -0.06% | 4/8 |
| 256 → 8 | cpu-op-rms | 4548.5 | 4548.5 | 205.7 | 216.6 | 4.84 | 5.987 | 5.780–6.539 | -1.59% | 3/8 |
| 256 → 8 | cpu-op-rms+delta | 4381.7 | 4381.7 | 202.8 | 212.7 | 4.91 | 5.807 | 5.737–6.520 | +0.94% | 6/8 |
| 1024 → 8 | cpu | 18099.1 | 18099.1 | 209.6 | 223.7 | 4.76 | 19.564 | 18.983–22.110 | — | — |
| 1024 → 8 | cpu-op-delta | 18020.5 | 18020.5 | 209.0 | 226.8 | 4.73 | 19.489 | 18.687–21.101 | +1.73% | 5/8 |
| 1024 → 8 | cpu-op-rms | 18981.9 | 18981.9 | 210.8 | 230.5 | 4.65 | 20.513 | 19.197–35.586 | +0.13% | 4/8 |
| 1024 → 8 | cpu-op-rms+delta | 18795.1 | 18795.1 | 212.2 | 223.7 | 4.66 | 20.302 | 18.610–22.332 | -0.61% | 3/8 |

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 255.3 | 255.3 | 45.4 | 49.5 | 21.81 | 0.579 | 0.559–0.686 | — | — |
| 32 → 8 | cpu-op-delta | 250.1 | 250.1 | 45.5 | 49.1 | 21.73 | 0.570 | 0.566–0.616 | +1.66% | 5/8 |
| 32 → 8 | cpu-op-rms | 250.9 | 250.9 | 45.1 | 46.7 | 22.05 | 0.572 | 0.548–0.655 | +3.63% | 5/8 |
| 32 → 8 | cpu-op-rms+delta | 247.7 | 247.7 | 45.2 | 49.8 | 21.68 | 0.574 | 0.556–0.615 | +1.94% | 5/8 |
| 256 → 8 | cpu | 1189.5 | 1189.5 | 45.5 | 52.0 | 21.31 | 1.516 | 1.499–1.694 | — | — |
| 256 → 8 | cpu-op-delta | 1117.0 | 1117.0 | 45.5 | 51.9 | 21.51 | 1.444 | 1.437–1.663 | +4.14% | 7/8 |
| 256 → 8 | cpu-op-rms | 1193.4 | 1193.4 | 45.5 | 51.4 | 21.63 | 1.523 | 1.457–1.688 | -0.36% | 4/8 |
| 256 → 8 | cpu-op-rms+delta | 1079.3 | 1079.3 | 45.4 | 48.0 | 21.66 | 1.401 | 1.374–1.422 | +7.25% | 8/8 |
| 1024 → 8 | cpu | 4593.4 | 4593.4 | 47.1 | 56.5 | 20.57 | 4.935 | 4.899–5.183 | — | — |
| 1024 → 8 | cpu-op-delta | 4381.9 | 4381.9 | 47.2 | 57.0 | 20.45 | 4.729 | 4.634–5.092 | +3.57% | 7/8 |
| 1024 → 8 | cpu-op-rms | 4454.8 | 4454.8 | 47.0 | 56.1 | 20.59 | 4.797 | 4.753–4.931 | +3.12% | 7/8 |
| 1024 → 8 | cpu-op-rms+delta | 4279.7 | 4279.7 | 46.9 | 56.3 | 20.63 | 4.618 | 4.512–4.761 | +7.85% | 8/8 |
