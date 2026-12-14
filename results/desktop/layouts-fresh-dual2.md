# Interleaved measurements of two CPU builds

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both executables zero the first MTP predecessor for fresh requests. Base uses the Q8 dispatch code from `80651be`. Test uses the paired register halves from `f2ec8b6`. Both use the same launcher options. The individual trial files include SHA-256 hashes of both executables. The Qwen4 MTP limit is 1. Both use recent candidates and a 4,096-token prefix. The proposed and accepted token counts must agree across all trials of each case.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | base | 300.5 | 300.5 | 59.5 | 76.4 | 26.35 | 2.692 | 2.526–2.882 | — | — |
| 32 → 64 | test | 264.7 | 264.7 | 60.0 | 70.7 | 26.12 | 2.689 | 2.573–2.798 | +1.87% | 4/6 |
| 256 → 64 | base | 1241.7 | 1241.7 | 60.3 | 70.6 | 24.25 | 3.861 | 3.797–3.962 | — | — |
| 256 → 64 | test | 1250.6 | 1250.6 | 60.7 | 72.3 | 23.60 | 3.951 | 3.855–4.153 | -3.13% | 1/6 |
