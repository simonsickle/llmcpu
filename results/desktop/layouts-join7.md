# Interleaved measurements of Qwen4 activation layouts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

All servers offer up to 7 guesses from the same recent vocabulary. The full verification group has 8 positions. The original keeps one vector per token. Transpose shares a weight load between two panels with independent scale vectors. Output tokens and both proposal and acceptance counts must agree in every trial.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 278.3 | 278.3 | 0.0 | 123.1 | 22.12 | 3.128 | 3.064–3.725 | — | — |
| 32 → 64 | cpu-transpose | 265.1 | 265.1 | 0.0 | 113.1 | 24.14 | 2.869 | 2.782–3.152 | +9.47% | 6/6 |
| 256 → 64 | cpu | 1401.5 | 1401.5 | 0.0 | 133.9 | 17.26 | 5.007 | 4.817–5.340 | — | — |
| 256 → 64 | cpu-transpose | 1281.6 | 1281.6 | 0.0 | 123.6 | 18.84 | 4.632 | 4.536–5.351 | +6.64% | 5/6 |
