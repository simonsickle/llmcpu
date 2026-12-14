# Interleaved measurements of Qwen4 activation layouts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

All servers offer up to 2 guesses from the same recent vocabulary. The full verification group has 3 positions. The original keeps one vector per token. Transpose shares a weight load between two panels with independent scale vectors. Output tokens and both proposal and acceptance counts must agree in every trial.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 260.2 | 260.2 | 0.0 | 78.5 | 28.91 | 2.468 | 2.392–2.985 | — | — |
| 32 → 64 | cpu-transpose | 262.4 | 262.4 | 0.0 | 72.8 | 31.34 | 2.266 | 2.238–2.624 | +7.93% | 6/6 |
| 256 → 64 | cpu | 1261.2 | 1261.2 | 68.6 | 82.3 | 25.41 | 3.772 | 3.658–3.874 | — | — |
| 256 → 64 | cpu-transpose | 1262.1 | 1262.1 | 60.9 | 73.4 | 28.07 | 3.539 | 3.440–3.696 | +4.65% | 6/6 |
