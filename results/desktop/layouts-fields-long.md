# Interleaved measurements of two CPU builds

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Base is an earlier CPU executable. Test is the current executable. Both use the same launcher options. The individual trial files include SHA-256 hashes of both executables.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 12 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 → 128 | base | 1201.5 | 1201.5 | 45.5 | 52.7 | 21.44 | 7.168 | 7.045–7.413 | — | — |
| 256 → 128 | test | 1176.0 | 1176.0 | 45.4 | 52.2 | 21.46 | 7.122 | 7.005–7.429 | +0.63% | 7/12 |
