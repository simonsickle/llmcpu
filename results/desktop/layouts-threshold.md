# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Long packs diagonal Q8_0 panels for batches of at least 256 tokens, with 96-block segments for wide matrices. The control uses the standard ordered panel.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 254.0 | 254.0 | 45.0 | 47.1 | 22.04 | 0.573 | 0.555–0.600 | — | — |
| 32 → 8 | cpu-panel-long | 253.1 | 253.1 | 45.5 | 48.3 | 21.89 | 0.572 | 0.548–0.617 | -0.75% | 4/8 |
| 256 → 8 | cpu | 1165.0 | 1165.0 | 45.4 | 49.0 | 21.66 | 1.489 | 1.475–1.664 | — | — |
| 256 → 8 | cpu-panel-long | 1151.3 | 1151.3 | 45.7 | 52.8 | 21.23 | 1.497 | 1.476–1.539 | -0.19% | 4/8 |
| 512 → 8 | cpu | 2209.5 | 2209.5 | 46.0 | 50.7 | 21.33 | 2.543 | 2.480–2.602 | — | — |
| 512 → 8 | cpu-panel-long | 2150.5 | 2150.5 | 45.9 | 50.3 | 21.23 | 2.478 | 2.438–2.730 | +3.25% | 6/8 |
| 1024 → 8 | cpu | 4573.5 | 4573.5 | 47.4 | 54.3 | 20.38 | 4.939 | 4.870–5.277 | — | — |
| 1024 → 8 | cpu-panel-long | 4440.8 | 4440.8 | 48.0 | 55.5 | 19.98 | 4.834 | 4.683–4.960 | +1.85% | 8/8 |
