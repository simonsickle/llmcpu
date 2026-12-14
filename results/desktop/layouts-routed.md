# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Upper omits the zero low halves of eligible FP32 weights and restores them before arithmetic. Joint8 combines upper with one dictionary per Q8_0 expert for both coefficients and scales. Joint includes Q5_0 as well. Routed8 and routed also use the corresponding joint dictionaries on groups of prompt tokens.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 421.0 | 421.0 | 50.9 | 59.7 | 18.81 | 1.219 | 1.187–1.267 | — | — |
| 32 → 16 | cpu-joint8 | 438.8 | 438.8 | 48.5 | 55.3 | 20.12 | 1.179 | 1.148–1.268 | +3.01% | 7/8 |
| 32 → 16 | cpu-routed8 | 416.5 | 416.5 | 48.4 | 55.9 | 20.23 | 1.160 | 1.137–1.182 | +5.68% | 8/8 |
| 32 → 16 | cpu-routed | 402.2 | 402.2 | 48.5 | 54.6 | 20.21 | 1.143 | 1.132–1.205 | +5.57% | 7/8 |
| 32 → 64 | cpu | 418.9 | 418.9 | 50.9 | 56.6 | 19.12 | 3.720 | 3.648–3.755 | — | — |
| 32 → 64 | cpu-joint8 | 423.9 | 423.9 | 48.6 | 55.6 | 19.95 | 3.584 | 3.518–3.676 | +3.67% | 8/8 |
| 32 → 64 | cpu-routed8 | 402.9 | 402.9 | 48.8 | 55.5 | 19.97 | 3.559 | 3.503–3.647 | +3.78% | 8/8 |
| 32 → 64 | cpu-routed | 409.9 | 409.9 | 48.8 | 54.7 | 20.12 | 3.545 | 3.518–3.628 | +3.98% | 8/8 |
| 128 → 16 | cpu | 1123.7 | 1123.7 | 51.6 | 59.6 | 18.87 | 1.925 | 1.897–1.957 | — | — |
| 128 → 16 | cpu-joint8 | 1122.4 | 1122.4 | 49.4 | 58.7 | 19.71 | 1.897 | 1.852–1.958 | +1.04% | 5/8 |
| 128 → 16 | cpu-routed8 | 1107.3 | 1107.3 | 49.5 | 53.2 | 20.04 | 1.858 | 1.840–1.937 | +3.27% | 7/8 |
| 128 → 16 | cpu-routed | 1091.9 | 1091.9 | 49.6 | 56.1 | 19.80 | 1.857 | 1.827–1.950 | +3.59% | 7/8 |
| 128 → 64 | cpu | 1123.8 | 1123.8 | 51.9 | 59.3 | 18.70 | 4.489 | 4.423–4.646 | — | — |
| 128 → 64 | cpu-joint8 | 1122.4 | 1122.4 | 49.6 | 56.9 | 19.77 | 4.315 | 4.290–4.594 | +3.88% | 7/8 |
| 128 → 64 | cpu-routed8 | 1105.5 | 1105.5 | 49.7 | 57.1 | 19.65 | 4.310 | 4.261–4.361 | +4.00% | 8/8 |
| 128 → 64 | cpu-routed | 1103.9 | 1103.9 | 49.8 | 56.0 | 19.77 | 4.293 | 4.247–4.432 | +4.14% | 8/8 |
| 512 → 16 | cpu | 3398.7 | 3398.7 | 54.1 | 62.0 | 18.10 | 4.236 | 4.194–4.531 | — | — |
| 512 → 16 | cpu-joint8 | 3454.5 | 3454.5 | 52.0 | 58.8 | 18.89 | 4.255 | 4.164–4.651 | -0.48% | 4/8 |
| 512 → 16 | cpu-routed8 | 3442.5 | 3442.5 | 52.1 | 59.6 | 18.65 | 4.252 | 4.159–4.449 | -0.83% | 3/8 |
| 512 → 16 | cpu-routed | 3388.6 | 3388.6 | 52.2 | 59.1 | 18.93 | 4.187 | 4.124–4.388 | +1.05% | 6/8 |
| 512 → 64 | cpu | 3448.1 | 3448.1 | 54.4 | 62.2 | 17.94 | 6.960 | 6.812–7.193 | — | — |
| 512 → 64 | cpu-joint8 | 3450.6 | 3450.6 | 52.1 | 59.4 | 18.78 | 6.828 | 6.724–7.134 | +2.28% | 7/8 |
| 512 → 64 | cpu-routed8 | 3457.4 | 3457.4 | 52.1 | 58.8 | 18.78 | 6.835 | 6.702–7.085 | +2.46% | 6/8 |
| 512 → 64 | cpu-routed | 3359.1 | 3359.1 | 52.2 | 58.8 | 18.65 | 6.740 | 6.674–6.786 | +3.64% | 8/8 |
