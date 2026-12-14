# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Panel labels specify the maximum rows, tokens and tail jobs per worker for Q8_0. Shape selects the strip by matrix dimensions and input length. Both sides use diagonal packing.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 250.3 | 250.3 | 44.8 | 47.2 | 22.08 | 0.573 | 0.551–0.615 | — | — |
| 32 → 8 | cpu-panel-128x64x2 | 256.1 | 256.1 | 45.2 | 46.3 | 22.12 | 0.574 | 0.561–0.616 | -0.64% | 3/8 |
| 32 → 8 | cpu-panel-64x16x1 | 255.3 | 255.3 | 45.0 | 49.2 | 21.85 | 0.579 | 0.555–0.595 | +1.45% | 5/8 |
| 32 → 8 | cpu-panel-shape | 248.3 | 248.3 | 44.9 | 48.1 | 21.98 | 0.569 | 0.549–0.615 | +0.22% | 4/8 |
| 128 → 8 | cpu | 699.1 | 699.1 | 45.0 | 49.4 | 21.72 | 1.024 | 0.985–1.051 | — | — |
| 128 → 8 | cpu-panel-128x64x2 | 687.8 | 687.8 | 45.3 | 50.7 | 21.73 | 1.012 | 0.993–1.058 | -0.02% | 4/8 |
| 128 → 8 | cpu-panel-64x16x1 | 715.5 | 715.5 | 45.5 | 50.3 | 21.63 | 1.039 | 1.006–1.083 | -1.14% | 2/8 |
| 128 → 8 | cpu-panel-shape | 680.1 | 680.1 | 45.2 | 49.7 | 21.66 | 1.000 | 0.974–1.033 | +1.98% | 7/8 |
| 512 → 8 | cpu | 2169.2 | 2169.2 | 46.4 | 52.2 | 21.11 | 2.501 | 2.491–2.651 | — | — |
| 512 → 8 | cpu-panel-128x64x2 | 2269.7 | 2269.7 | 46.5 | 52.3 | 20.91 | 2.612 | 2.558–2.756 | -4.13% | 1/8 |
| 512 → 8 | cpu-panel-64x16x1 | 2189.7 | 2189.7 | 46.2 | 53.4 | 20.66 | 2.531 | 2.488–2.722 | -0.58% | 3/8 |
| 512 → 8 | cpu-panel-shape | 2237.2 | 2237.2 | 46.8 | 53.0 | 20.78 | 2.576 | 2.488–2.725 | -2.31% | 3/8 |
| 1024 → 8 | cpu | 4484.1 | 4484.1 | 47.3 | 55.1 | 20.17 | 4.828 | 4.763–4.973 | — | — |
| 1024 → 8 | cpu-panel-128x64x2 | 4737.4 | 4737.4 | 47.1 | 54.0 | 20.63 | 5.075 | 4.991–5.157 | -4.63% | 0/8 |
| 1024 → 8 | cpu-panel-64x16x1 | 4653.3 | 4653.3 | 47.9 | 54.9 | 20.11 | 4.996 | 4.792–5.195 | -3.91% | 3/8 |
| 1024 → 8 | cpu-panel-shape | 4472.8 | 4472.8 | 47.4 | 54.3 | 20.43 | 4.815 | 4.725–4.912 | +0.93% | 6/8 |
