# Interleaved measurements of Qwen4 activation layouts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

All servers offer up to 6 guesses from the same recent vocabulary. The full verification group has 7 positions. The original keeps one vector per token. Transpose shares a weight load between two panels with independent scale vectors. Output tokens and both proposal and acceptance counts must agree in every trial.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 269.2 | 269.2 | 0.0 | 119.1 | 22.88 | 3.021 | 2.891–3.380 | — | — |
| 32 → 64 | cpu-transpose | 261.7 | 261.7 | 0.0 | 101.8 | 25.54 | 2.724 | 2.665–2.907 | +8.99% | 6/6 |
| 256 → 64 | cpu | 1229.7 | 1229.7 | 0.0 | 123.0 | 18.65 | 4.606 | 4.551–4.692 | — | — |
| 256 → 64 | cpu-transpose | 1236.0 | 1236.0 | 0.0 | 104.4 | 20.86 | 4.256 | 4.175–4.319 | +7.94% | 6/6 |
