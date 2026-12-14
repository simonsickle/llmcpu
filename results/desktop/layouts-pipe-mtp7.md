# Interleaved measurements of joined Qwen4 experts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both servers propose up to 7 tokens using recent candidates. The cpu-pipe server keeps each expert on one worker through verification widths up to 8. The control uses separate graph operations. Both must give identical outputs, proposal counts and accepted counts for every repetition of a case.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 253.3 | 253.3 | 0.0 | 121.6 | 22.59 | 3.050 | 3.032–3.484 | — | — |
| 32 → 64 | cpu-pipe | 268.5 | 268.5 | 0.0 | 122.7 | 22.16 | 3.104 | 3.033–3.379 | -0.94% | 3/6 |
| 256 → 64 | cpu | 1238.0 | 1238.0 | 0.0 | 131.7 | 18.16 | 4.700 | 4.671–4.857 | — | — |
| 256 → 64 | cpu-pipe | 1299.4 | 1299.4 | 0.0 | 135.9 | 18.17 | 4.774 | 4.712–4.973 | -1.43% | 0/6 |
