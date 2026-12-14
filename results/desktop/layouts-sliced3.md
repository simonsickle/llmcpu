# Interleaved measurements of Qwen4 transposed Q8 inputs with up to 3 guesses

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Both variants transpose the same inputs. Sliced keeps up to 27 KiB of the input panels in each pass on P-cores when the full panels occupy at least 48 KiB. Both require identical tokens and counts of proposed and accepted guesses.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | cpu-transpose | 267.0 | 267.0 | 0.0 | 79.0 | 31.59 | 2.259 | 2.196–2.865 | — | — |
| 32 → 64 | cpu-sliced | 269.1 | 269.1 | 0.0 | 82.6 | 31.48 | 2.279 | 2.168–2.482 | +1.18% | 5/8 |
| 256 → 64 | cpu-transpose | 1279.7 | 1279.7 | 0.0 | 80.7 | 27.00 | 3.634 | 3.536–4.032 | — | — |
| 256 → 64 | cpu-sliced | 1335.8 | 1335.8 | 0.0 | 83.3 | 26.29 | 3.698 | 3.562–4.092 | -2.03% | 1/8 |
