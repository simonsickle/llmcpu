# Interleaved measurements of joined Qwen4 experts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both servers propose up to 3 tokens using recent candidates. The cpu-pipe server keeps each expert on one worker through verification widths up to 4. The control uses separate graph operations. Both must give identical outputs, proposal counts and accepted counts for every repetition of a case.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 259.1 | 259.1 | 0.0 | 88.1 | 29.67 | 2.382 | 2.345–2.590 | — | — |
| 32 → 64 | cpu-pipe | 253.9 | 253.9 | 0.0 | 86.4 | 29.73 | 2.377 | 2.320–2.474 | +1.27% | 4/6 |
| 256 → 64 | cpu | 1261.2 | 1261.2 | 0.0 | 93.5 | 24.14 | 3.894 | 3.753–3.961 | — | — |
| 256 → 64 | cpu-pipe | 1276.2 | 1276.2 | 0.0 | 91.0 | 24.60 | 3.871 | 3.796–3.962 | -0.34% | 3/6 |
