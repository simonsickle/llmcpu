# Interleaved measurements of two CPU builds

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both executables zero the first MTP predecessor for fresh requests. Base uses the Q8 dispatch code from `80651be`. Test uses the paired register halves from `f2ec8b6`. Both use the same launcher options. The individual trial files include SHA-256 hashes of both executables. The Qwen4 MTP limit is 3. Both use recent candidates and a 4,096-token prefix. The proposed and accepted token counts must agree across all trials of each case.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | base | 254.2 | 254.2 | 0.0 | 90.4 | 29.32 | 2.403 | 2.304–2.583 | — | — |
| 32 → 64 | test | 265.6 | 265.6 | 0.0 | 85.1 | 30.00 | 2.375 | 2.354–2.648 | +0.14% | 3/6 |
| 256 → 64 | base | 1242.4 | 1242.4 | 0.0 | 87.6 | 24.52 | 3.814 | 3.732–3.974 | — | — |
| 256 → 64 | test | 1344.1 | 1344.1 | 0.0 | 89.7 | 24.43 | 3.994 | 3.800–4.118 | -2.73% | 0/6 |
