# Interleaved measurements of Qwen4 activation layouts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

All servers offer up to 1 guesses from the same recent vocabulary. The full verification group has 2 positions. The original keeps one vector per token. Dual shares scales between two halves. Transpose shares one vector of scale products across every four-byte stripe. Output tokens and both proposal and acceptance counts must agree in every trial.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 269.5 | 269.5 | 59.7 | 67.1 | 27.33 | 2.571 | 2.544–2.904 | — | — |
| 32 → 64 | cpu-dual | 283.9 | 283.9 | 60.0 | 68.6 | 26.62 | 2.670 | 2.603–2.805 | -2.81% | 1/6 |
| 32 → 64 | cpu-transpose | 274.2 | 274.2 | 54.2 | 61.6 | 29.86 | 2.423 | 2.351–2.542 | +8.02% | 6/6 |
| 256 → 64 | cpu | 1238.7 | 1238.7 | 60.8 | 72.4 | 23.86 | 3.888 | 3.817–3.942 | — | — |
| 256 → 64 | cpu-dual | 1262.5 | 1262.5 | 61.1 | 74.7 | 23.45 | 3.948 | 3.901–4.243 | -1.78% | 1/6 |
| 256 → 64 | cpu-transpose | 1286.1 | 1286.1 | 55.3 | 64.4 | 26.27 | 3.716 | 3.556–3.864 | +5.50% | 5/6 |
