# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Fold6 multiplies each signed Q6_K code by its group scale once per prompt tile.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen38

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 725.3 | 725.3 | 201.5 | 219.1 | 4.91 | 3.776 | 3.713–4.222 | — | — |
| 32 → 16 | cpu-fold6 | 694.4 | 694.4 | 201.8 | 216.6 | 4.93 | 3.735 | 3.684–4.393 | +1.14% | 5/6 |
| 32 → 128 | cpu | 713.0 | 713.0 | 202.5 | 219.5 | 4.90 | 26.674 | 26.607–27.688 | — | — |
| 32 → 128 | cpu-fold6 | 697.6 | 697.6 | 202.8 | 218.6 | 4.89 | 26.626 | 26.548–27.202 | +0.30% | 5/6 |
| 512 → 16 | cpu | 9501.2 | 9501.2 | 204.6 | 220.4 | 4.87 | 12.579 | 12.001–13.905 | — | — |
| 512 → 16 | cpu-fold6 | 8363.7 | 8363.7 | 204.0 | 222.0 | 4.86 | 11.442 | 11.291–12.691 | +7.55% | 6/6 |
| 512 → 128 | cpu | 9090.3 | 9090.3 | 205.2 | 220.3 | 4.84 | 35.419 | 35.274–36.492 | — | — |
| 512 → 128 | cpu-fold6 | 8393.2 | 8393.2 | 204.2 | 219.6 | 4.86 | 34.536 | 34.346–35.328 | +2.66% | 6/6 |
