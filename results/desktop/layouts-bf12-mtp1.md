# Interleaved measurements of Qwen4 BF16 verification with up to 1 guesses

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both servers map the high-byte tables and transpose the same Q8_0 activations. The control uses compact weights for individual BF16 products where applicable. Group also shares each decoded vector between two or three positions during verification. Every output token, proposal count and acceptance count must agree.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu-transpose | 264.6 | 264.6 | 54.1 | 64.4 | 29.25 | 2.420 | 2.363–2.555 | — | — |
| 32 → 64 | cpu-bf12-group | 249.9 | 249.9 | 54.0 | 63.4 | 29.43 | 2.388 | 2.352–2.548 | +0.82% | 4/6 |
| 256 → 64 | cpu-transpose | 1232.6 | 1232.6 | 55.1 | 64.1 | 25.87 | 3.693 | 3.651–3.806 | — | — |
| 256 → 64 | cpu-bf12-group | 1286.8 | 1286.8 | 55.0 | 65.6 | 25.88 | 3.733 | 3.609–3.954 | -1.33% | 3/6 |
