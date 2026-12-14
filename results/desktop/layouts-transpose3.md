# Interleaved measurements of Qwen4 activation layouts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

All servers offer up to 3 guesses from the same recent vocabulary. The full verification group has 4 positions. The original keeps one vector per token. Dual shares scales between two halves. Transpose shares one vector of scale products across every four-byte stripe. Output tokens and both proposal and acceptance counts must agree in every trial.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 285.8 | 285.8 | 0.0 | 82.7 | 29.61 | 2.401 | 2.330–2.693 | — | — |
| 32 → 64 | cpu-dual | 250.6 | 250.6 | 0.0 | 82.8 | 30.49 | 2.316 | 2.266–2.501 | +3.55% | 5/6 |
| 32 → 64 | cpu-transpose | 252.0 | 252.0 | 0.0 | 77.6 | 32.25 | 2.194 | 2.121–2.295 | +9.62% | 6/6 |
| 256 → 64 | cpu | 1270.4 | 1270.4 | 0.0 | 88.2 | 24.38 | 3.895 | 3.816–3.979 | — | — |
| 256 → 64 | cpu-dual | 1237.4 | 1237.4 | 0.0 | 86.7 | 24.82 | 3.763 | 3.730–3.864 | +2.99% | 6/6 |
| 256 → 64 | cpu-transpose | 1243.0 | 1243.0 | 0.0 | 81.3 | 26.87 | 3.591 | 3.552–3.670 | +7.79% | 6/6 |
