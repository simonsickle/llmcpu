# Interleaved measurements of Qwen4 transposed Q8 inputs with up to 7 guesses

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both variants transpose the same inputs. Sliced keeps up to 27 KiB of the input panels in each pass on P-cores when the full panels occupy at least 48 KiB. Both require identical tokens and counts of proposed and accepted guesses.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu-transpose | 254.8 | 254.8 | 0.0 | 110.6 | 24.54 | 2.817 | 2.754–3.391 | — | — |
| 32 → 64 | cpu-sliced | 265.3 | 265.3 | 0.0 | 116.3 | 23.84 | 2.908 | 2.835–3.066 | -2.98% | 1/8 |
| 256 → 64 | cpu-transpose | 1245.0 | 1245.0 | 0.0 | 121.1 | 19.99 | 4.430 | 4.240–4.640 | — | — |
| 256 → 64 | cpu-sliced | 1248.3 | 1248.3 | 0.0 | 114.8 | 20.04 | 4.401 | 4.314–4.572 | +0.07% | 4/8 |
