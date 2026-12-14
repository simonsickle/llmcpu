# Interleaved measurements of Qwen4 BF16 verification with up to 2 guesses

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both servers map the high-byte tables and transpose the same Q8_0 activations. The control uses compact weights for individual BF16 products where applicable. Group also shares each decoded vector between two or three positions during verification. Every output token, proposal count and acceptance count must agree.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu-transpose | 269.8 | 269.8 | 0.0 | 73.3 | 30.76 | 2.322 | 2.206–2.383 | — | — |
| 32 → 64 | cpu-bf12-group | 261.7 | 261.7 | 0.0 | 72.1 | 31.42 | 2.252 | 2.182–2.474 | +1.04% | 4/6 |
| 256 → 64 | cpu-transpose | 1250.7 | 1250.7 | 61.5 | 72.5 | 28.29 | 3.494 | 3.402–3.631 | — | — |
| 256 → 64 | cpu-bf12-group | 1267.2 | 1267.2 | 60.9 | 73.6 | 28.02 | 3.552 | 3.422–3.591 | -1.23% | 2/6 |
