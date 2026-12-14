# Interleaved measurements of Qwen4 two-row assembly under four-position verification

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

All three servers transpose four inputs. The control computes one output row at a time. Twin shares the correction for each stripe between two rows. Integer also shares the input load and converts the signed integer sums directly on P-cores at widths of 4,096 and above. Each request uses up to three recent-vocabulary guesses. Every token, proposal count and acceptance count must match across servers.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 12 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu-transpose | 264.5 | 264.5 | 0.0 | 77.5 | 32.40 | 2.207 | 2.109–2.432 | — | — |
| 32 → 64 | cpu-twin | 260.4 | 260.4 | 0.0 | 83.9 | 30.91 | 2.315 | 2.222–2.436 | -3.17% | 1/12 |
| 32 → 64 | cpu-integer | 264.4 | 264.4 | 0.0 | 82.7 | 30.89 | 2.309 | 2.244–2.491 | -4.36% | 0/12 |
| 256 → 64 | cpu-transpose | 1255.9 | 1255.9 | 0.0 | 79.5 | 26.74 | 3.628 | 3.543–4.097 | — | — |
| 256 → 64 | cpu-twin | 1258.9 | 1258.9 | 0.0 | 84.9 | 25.52 | 3.767 | 3.657–3.882 | -3.96% | 2/12 |
| 256 → 64 | cpu-integer | 1241.1 | 1241.1 | 0.0 | 85.3 | 25.30 | 3.742 | 3.648–3.929 | -1.84% | 4/12 |
