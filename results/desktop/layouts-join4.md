# Interleaved measurements of Qwen4 activation layouts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

All servers offer up to 4 guesses from the same recent vocabulary. The full verification group has 5 positions. The original keeps one vector per token. Transpose shares a weight load between two panels with independent scale vectors. Output tokens and both proposal and acceptance counts must agree in every trial.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 269.0 | 269.0 | 0.0 | 111.3 | 26.01 | 2.682 | 2.583–2.896 | — | — |
| 32 → 64 | cpu-transpose | 278.4 | 278.4 | 0.0 | 85.6 | 30.19 | 2.342 | 2.279–2.446 | +12.95% | 6/6 |
| 256 → 64 | cpu | 1308.4 | 1308.4 | 0.0 | 105.7 | 21.61 | 4.210 | 4.140–5.468 | — | — |
| 256 → 64 | cpu-transpose | 1355.6 | 1355.6 | 0.0 | 94.8 | 24.31 | 3.947 | 3.788–4.113 | +7.73% | 6/6 |
