# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Fold6 multiplies each signed Q6_K code by its group scale once per prompt tile. Tiles changes the Q4_K work allocation. Both runs use Fold6.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen38

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 674.1 | 674.1 | 200.9 | 216.7 | 4.94 | 3.733 | 3.686–4.024 | — | — |
| 32 → 16 | cpu-tiles-both | 663.1 | 663.1 | 201.3 | 215.7 | 4.94 | 3.697 | 3.646–5.158 | +0.25% | 3/6 |
| 32 → 128 | cpu | 647.5 | 647.5 | 202.3 | 218.4 | 4.91 | 26.567 | 26.354–26.750 | — | — |
| 32 → 128 | cpu-tiles-both | 632.7 | 632.7 | 201.8 | 217.7 | 4.92 | 26.469 | 26.381–27.596 | +0.15% | 4/6 |
| 512 → 16 | cpu | 8412.4 | 8412.4 | 208.8 | 229.4 | 4.73 | 11.578 | 11.182–12.868 | — | — |
| 512 → 16 | cpu-tiles-both | 7471.9 | 7471.9 | 204.9 | 222.7 | 4.84 | 10.663 | 10.396–11.609 | +6.34% | 5/6 |
| 512 → 128 | cpu | 8296.2 | 8296.2 | 204.1 | 219.2 | 4.86 | 34.401 | 34.135–35.616 | — | — |
| 512 → 128 | cpu-tiles-both | 7466.5 | 7466.5 | 204.7 | 221.4 | 4.84 | 33.659 | 33.614–34.978 | +1.68% | 5/6 |
