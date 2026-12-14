# Interleaved measurements of Qwen4 BF16 verification with up to 3 guesses

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both servers map the high-byte tables and transpose the same Q8_0 activations. The control uses compact weights for individual BF16 products where applicable. Group also shares each decoded vector between two or three positions during verification. Every output token, proposal count and acceptance count must agree.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu-transpose | 254.0 | 254.0 | 0.0 | 82.9 | 31.79 | 2.230 | 2.159–2.453 | — | — |
| 32 → 64 | cpu-bf12-group | 245.6 | 245.6 | 0.0 | 77.8 | 32.55 | 2.181 | 2.110–2.416 | +1.54% | 4/6 |
| 256 → 64 | cpu-transpose | 1289.6 | 1289.6 | 0.0 | 82.3 | 26.31 | 3.657 | 3.599–3.747 | — | — |
| 256 → 64 | cpu-bf12-group | 1225.6 | 1225.6 | 0.0 | 79.0 | 26.55 | 3.593 | 3.571–3.615 | +1.36% | 6/6 |
