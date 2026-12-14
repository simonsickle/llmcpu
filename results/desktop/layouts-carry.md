# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Carry retains all partial sums across 96-block chunks for wide Q8_0 dot products. Both the control and candidate use diagonal packing.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 243.6 | 243.6 | 45.8 | 49.6 | 21.80 | 0.566 | 0.549–0.637 | — | — |
| 32 → 8 | cpu-panel-carry | 249.1 | 249.1 | 45.2 | 48.3 | 21.93 | 0.569 | 0.557–0.589 | -0.84% | 3/8 |
| 128 → 8 | cpu | 690.1 | 690.1 | 45.2 | 51.1 | 21.72 | 1.013 | 0.991–1.036 | — | — |
| 128 → 8 | cpu-panel-carry | 692.8 | 692.8 | 45.4 | 51.6 | 21.55 | 1.031 | 0.997–1.070 | -0.90% | 1/8 |
| 512 → 8 | cpu | 2252.8 | 2252.8 | 47.1 | 54.4 | 20.80 | 2.593 | 2.492–2.759 | — | — |
| 512 → 8 | cpu-panel-carry | 2153.5 | 2153.5 | 46.1 | 52.4 | 21.07 | 2.493 | 2.470–2.550 | +2.92% | 8/8 |
| 1024 → 8 | cpu | 4613.6 | 4613.6 | 47.5 | 56.7 | 20.42 | 4.967 | 4.906–5.020 | — | — |
| 1024 → 8 | cpu-panel-carry | 4477.1 | 4477.1 | 47.7 | 56.6 | 20.34 | 4.831 | 4.719–5.156 | +2.95% | 6/8 |
