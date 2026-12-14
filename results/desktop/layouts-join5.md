# Interleaved measurements of Qwen4 activation layouts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

All servers offer up to 5 guesses from the same recent vocabulary. The full verification group has 6 positions. The original keeps one vector per token. Transpose shares a weight load between two panels with independent scale vectors. Output tokens and both proposal and acceptance counts must agree in every trial.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 271.8 | 271.8 | 0.0 | 114.0 | 23.87 | 2.919 | 2.878–3.145 | — | — |
| 32 → 64 | cpu-transpose | 280.0 | 280.0 | 0.0 | 100.5 | 26.77 | 2.631 | 2.596–2.785 | +10.62% | 6/6 |
| 256 → 64 | cpu | 1256.8 | 1256.8 | 0.0 | 109.7 | 20.98 | 4.414 | 4.118–4.615 | — | — |
| 256 → 64 | cpu-transpose | 1232.9 | 1232.9 | 0.0 | 106.8 | 22.60 | 4.012 | 3.808–7.167 | +5.72% | 5/6 |
