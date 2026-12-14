# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Diagonal shares each Q5/Q8 activation broadcast between neighboring rows.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 → 8 | cpu | 1131.1 | 1131.1 | 52.6 | 56.4 | 18.85 | 1.507 | 1.485–1.582 | — | — |
| 128 → 8 | cpu-diagonal | 1121.0 | 1121.0 | 52.6 | 54.9 | 18.95 | 1.497 | 1.469–1.527 | +2.13% | 5/8 |
| 128 → 32 | cpu | 1129.3 | 1129.3 | 51.7 | 58.9 | 18.96 | 2.783 | 2.736–2.848 | — | — |
| 128 → 32 | cpu-diagonal | 1115.7 | 1115.7 | 51.9 | 59.4 | 18.89 | 2.746 | 2.729–2.918 | +0.82% | 5/8 |
| 512 → 8 | cpu | 3430.7 | 3430.7 | 54.8 | 63.9 | 17.68 | 3.825 | 3.765–3.994 | — | — |
| 512 → 8 | cpu-diagonal | 3371.5 | 3371.5 | 54.2 | 62.7 | 17.76 | 3.771 | 3.731–3.998 | +0.77% | 6/8 |
| 512 → 32 | cpu | 3414.9 | 3414.9 | 54.3 | 62.6 | 17.94 | 5.141 | 5.093–5.322 | — | — |
| 512 → 32 | cpu-diagonal | 3470.5 | 3470.5 | 54.2 | 61.8 | 18.12 | 5.174 | 5.080–5.365 | -1.23% | 3/8 |

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 8 | cpu | 237.8 | 237.8 | 45.1 | 48.6 | 21.86 | 0.557 | 0.550–0.614 | — | — |
| 32 → 8 | cpu-diagonal | 248.2 | 248.2 | 45.4 | 48.4 | 21.87 | 0.570 | 0.544–0.666 | -1.98% | 3/8 |
| 32 → 32 | cpu | 259.2 | 259.2 | 45.0 | 51.7 | 21.79 | 1.677 | 1.659–1.857 | — | — |
| 32 → 32 | cpu-diagonal | 243.2 | 243.2 | 45.0 | 51.8 | 21.73 | 1.666 | 1.632–1.817 | +1.69% | 6/8 |
| 256 → 8 | cpu | 1158.4 | 1158.4 | 45.3 | 48.8 | 21.66 | 1.488 | 1.463–1.624 | — | — |
| 256 → 8 | cpu-diagonal | 1144.3 | 1144.3 | 45.4 | 48.9 | 21.81 | 1.466 | 1.433–1.510 | +1.29% | 5/8 |
| 256 → 32 | cpu | 1154.5 | 1154.5 | 45.4 | 50.5 | 21.60 | 2.594 | 2.575–2.656 | — | — |
| 256 → 32 | cpu-diagonal | 1145.1 | 1145.1 | 45.5 | 52.5 | 21.30 | 2.607 | 2.574–2.714 | -0.24% | 2/8 |
| 1024 → 8 | cpu | 5338.0 | 5338.0 | 47.3 | 53.1 | 20.82 | 5.674 | 4.861–5.832 | — | — |
| 1024 → 8 | cpu-diagonal | 4882.3 | 4882.3 | 48.2 | 53.4 | 20.39 | 5.219 | 4.743–5.804 | +2.33% | 7/8 |
| 1024 → 32 | cpu | 4594.6 | 4594.6 | 47.4 | 55.9 | 20.37 | 6.115 | 6.042–6.358 | — | — |
| 1024 → 32 | cpu-diagonal | 4548.3 | 4548.3 | 47.4 | 54.5 | 20.71 | 6.037 | 5.900–6.270 | +1.71% | 5/8 |
