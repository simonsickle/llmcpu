# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Reuse visits consecutive output strips for the same 32-token input panel. Workers keep the last prepared panel within one matrix call. Reuse16 and reuse32 also give E-cores groups of 16 or 32 output rows, while P-cores can claim up to 64 rows at once. Each trace requires an actual reuse.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 4 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 → 8 | cpu | 1186.6 | 1186.6 | 46.0 | 51.0 | 21.42 | 1.511 | 1.497–1.554 | — | — |
| 256 → 8 | cpu-op-reuse | 1152.4 | 1152.4 | 47.3 | 56.1 | 20.55 | 1.507 | 1.480–1.599 | -0.50% | 2/4 |
| 256 → 8 | cpu-op-reuse16 | 1151.7 | 1151.7 | 45.4 | 48.3 | 21.84 | 1.475 | 1.451–1.712 | +3.11% | 3/4 |
| 256 → 8 | cpu-op-reuse32 | 1231.4 | 1231.4 | 46.0 | 50.1 | 21.26 | 1.555 | 1.464–1.703 | -1.68% | 2/4 |
| 512 → 8 | cpu | 2213.8 | 2213.8 | 45.8 | 49.4 | 21.63 | 2.538 | 2.532–2.594 | — | — |
| 512 → 8 | cpu-op-reuse | 2207.7 | 2207.7 | 46.0 | 49.6 | 21.52 | 2.539 | 2.518–2.683 | +0.03% | 2/4 |
| 512 → 8 | cpu-op-reuse16 | 2226.6 | 2226.6 | 46.0 | 49.3 | 21.47 | 2.553 | 2.491–2.688 | +0.57% | 2/4 |
| 512 → 8 | cpu-op-reuse32 | 2177.8 | 2177.8 | 46.0 | 50.5 | 21.35 | 2.509 | 2.482–2.534 | +1.82% | 4/4 |
| 2048 → 8 | cpu | 10021.5 | 10021.5 | 51.8 | 59.7 | 18.88 | 10.422 | 10.273–10.559 | — | — |
| 2048 → 8 | cpu-op-reuse | 10086.6 | 10086.6 | 50.4 | 54.9 | 19.51 | 10.439 | 10.158–11.091 | +0.87% | 3/4 |
| 2048 → 8 | cpu-op-reuse16 | 9889.8 | 9889.8 | 50.3 | 55.6 | 19.53 | 10.249 | 9.995–10.548 | +1.19% | 2/4 |
| 2048 → 8 | cpu-op-reuse32 | 9746.4 | 9746.4 | 49.5 | 53.5 | 19.88 | 10.099 | 9.982–10.391 | +3.09% | 3/4 |
