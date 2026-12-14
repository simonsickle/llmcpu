# Interleaved measurements of joined Qwen4 experts under speculative decoding

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both servers propose up to 1 tokens using recent candidates. The cpu-pipe server keeps each expert on one worker through verification widths up to 2. The control uses separate graph operations. Both must give identical outputs, proposal counts and accepted counts for every repetition of a case.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu | 253.3 | 253.3 | 59.7 | 75.6 | 25.36 | 2.745 | 2.546–3.072 | — | — |
| 32 → 64 | cpu-pipe | 276.2 | 276.2 | 59.5 | 71.7 | 26.32 | 2.648 | 2.638–2.908 | +0.66% | 3/6 |
| 256 → 64 | cpu | 1232.8 | 1232.8 | 60.0 | 71.5 | 23.98 | 3.866 | 3.793–4.058 | — | — |
| 256 → 64 | cpu-pipe | 1226.4 | 1226.4 | 60.0 | 69.3 | 24.27 | 3.824 | 3.787–3.913 | +1.74% | 4/6 |
