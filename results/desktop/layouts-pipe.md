# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Pipe keeps each selected Qwen4 expert on one worker through gate, up, activation and down at decode.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 262.9 | 262.9 | 45.4 | 53.8 | 21.19 | 3.241 | 3.168–3.367 | — | — |
| 32 → 64 | cpu-op-pipe | 248.1 | 248.1 | 44.3 | 49.9 | 22.18 | 3.091 | 3.074–3.343 | +3.82% | 8/8 |
| 512 → 64 | cpu | 2220.5 | 2220.5 | 46.4 | 52.3 | 21.04 | 5.211 | 5.123–5.248 | — | — |
| 512 → 64 | cpu-op-pipe | 2226.7 | 2226.7 | 45.5 | 52.4 | 21.44 | 5.150 | 5.113–5.381 | +0.36% | 5/8 |
