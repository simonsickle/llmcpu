# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

RMS also requires both endpoints of an error interval to round to the same float before accepting a parallel sum of squares.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 258.0 | 258.0 | 47.3 | 52.4 | 20.85 | 0.602 | 0.553–0.618 | — | — |
| 32 → 8 | cpu-op-rms | 243.4 | 243.4 | 45.1 | 48.7 | 21.90 | 0.564 | 0.552–0.610 | +3.94% | 7/8 |
| 32 → 64 | cpu | 246.3 | 246.3 | 45.2 | 53.2 | 21.10 | 3.227 | 3.112–3.279 | — | — |
| 32 → 64 | cpu-op-rms | 241.7 | 241.7 | 45.2 | 53.5 | 21.49 | 3.179 | 3.116–3.301 | +0.26% | 4/8 |
| 256 → 8 | cpu | 1203.3 | 1203.3 | 45.9 | 52.4 | 21.14 | 1.544 | 1.475–2.038 | — | — |
| 256 → 8 | cpu-op-rms | 1138.6 | 1138.6 | 45.3 | 51.5 | 21.63 | 1.461 | 1.451–1.500 | +5.47% | 8/8 |
| 256 → 64 | cpu | 1185.9 | 1185.9 | 45.4 | 51.0 | 21.46 | 4.185 | 4.059–4.290 | — | — |
| 256 → 64 | cpu-op-rms | 1132.9 | 1132.9 | 45.3 | 50.5 | 21.68 | 4.042 | 3.998–4.125 | +2.60% | 8/8 |
| 1024 → 8 | cpu | 4736.5 | 4736.5 | 47.2 | 56.3 | 20.57 | 5.082 | 4.941–5.235 | — | — |
| 1024 → 8 | cpu-op-rms | 4578.0 | 4578.0 | 47.2 | 55.1 | 20.60 | 4.917 | 4.797–5.063 | +4.05% | 6/8 |
| 1024 → 64 | cpu | 4780.5 | 4780.5 | 47.4 | 54.3 | 20.63 | 7.823 | 7.599–8.085 | — | — |
| 1024 → 64 | cpu-op-rms | 4429.4 | 4429.4 | 47.1 | 54.2 | 20.68 | 7.501 | 7.402–7.790 | +3.73% | 7/8 |
