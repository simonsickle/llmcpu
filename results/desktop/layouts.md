# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Upper omits the zero low halves of eligible FP32 weights and restores them before arithmetic. Palette and palette5 store Q8_0 and Q5_0 experts with reversible lookup tables. Palettes includes both. Compact adds upper to palette. Compact-all adds upper to both.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 453.2 | 453.2 | 50.9 | 55.1 | 19.42 | 1.230 | 1.202–1.331 | — | — |
| 32 → 16 | cpu-upper | 446.4 | 446.4 | 49.9 | 54.9 | 19.75 | 1.211 | 1.182–1.232 | +1.52% | 5/8 |
| 32 → 16 | cpu-palette | 446.0 | 446.0 | 49.7 | 53.3 | 19.94 | 1.195 | 1.184–1.301 | +2.40% | 7/8 |
| 32 → 16 | cpu-compact | 458.5 | 458.5 | 48.7 | 52.7 | 20.32 | 1.222 | 1.150–1.276 | -0.20% | 3/8 |
| 32 → 128 | cpu | 430.6 | 430.6 | 51.8 | 58.6 | 18.78 | 7.200 | 7.066–7.360 | — | — |
| 32 → 128 | cpu-upper | 440.3 | 440.3 | 50.9 | 59.0 | 19.10 | 7.074 | 7.026–7.280 | +2.08% | 7/8 |
| 32 → 128 | cpu-palette | 454.4 | 454.4 | 50.4 | 56.3 | 19.50 | 6.962 | 6.898–7.422 | +3.23% | 6/8 |
| 32 → 128 | cpu-compact | 423.2 | 423.2 | 49.7 | 56.6 | 19.66 | 6.914 | 6.767–7.295 | +4.27% | 8/8 |
| 512 → 16 | cpu | 3545.3 | 3545.3 | 54.6 | 64.5 | 17.61 | 4.390 | 4.356–5.072 | — | — |
| 512 → 16 | cpu-upper | 3573.4 | 3573.4 | 53.5 | 63.3 | 18.33 | 4.399 | 4.319–5.425 | +0.16% | 4/8 |
| 512 → 16 | cpu-palette | 3502.9 | 3502.9 | 53.5 | 62.8 | 18.13 | 4.335 | 4.298–4.588 | +1.43% | 6/8 |
| 512 → 16 | cpu-compact | 3515.4 | 3515.4 | 52.2 | 61.9 | 18.32 | 4.322 | 4.296–4.574 | +1.44% | 7/8 |
| 512 → 128 | cpu | 3634.6 | 3634.6 | 54.5 | 62.5 | 17.86 | 10.727 | 10.542–11.086 | — | — |
| 512 → 128 | cpu-upper | 3539.7 | 3539.7 | 53.6 | 60.8 | 18.28 | 10.499 | 10.424–11.025 | +1.31% | 8/8 |
| 512 → 128 | cpu-palette | 3551.4 | 3551.4 | 53.4 | 60.9 | 18.31 | 10.502 | 10.414–10.827 | +1.48% | 6/8 |
| 512 → 128 | cpu-compact | 3564.6 | 3564.6 | 52.6 | 60.8 | 18.57 | 10.459 | 10.324–10.688 | +2.32% | 8/8 |

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 257.9 | 257.9 | 45.2 | 52.7 | 21.65 | 0.949 | 0.936–1.366 | — | — |
| 32 → 16 | cpu-upper | 251.7 | 251.7 | 44.7 | 49.9 | 22.20 | 0.927 | 0.913–1.064 | +2.45% | 7/8 |
| 32 → 128 | cpu | 255.2 | 255.2 | 45.1 | 50.8 | 21.74 | 6.100 | 6.060–6.978 | — | — |
| 32 → 128 | cpu-upper | 251.3 | 251.3 | 44.7 | 50.6 | 21.90 | 6.070 | 6.004–6.149 | +0.99% | 7/8 |
| 512 → 16 | cpu | 2324.4 | 2324.4 | 46.6 | 51.8 | 21.09 | 3.035 | 2.994–3.096 | — | — |
| 512 → 16 | cpu-upper | 2313.3 | 2313.3 | 45.5 | 49.6 | 21.79 | 3.001 | 2.933–3.151 | +0.54% | 6/8 |
| 512 → 128 | cpu | 2310.9 | 2310.9 | 46.0 | 51.6 | 21.33 | 8.266 | 8.201–8.793 | — | — |
| 512 → 128 | cpu-upper | 2321.6 | 2321.6 | 45.5 | 51.3 | 21.53 | 8.249 | 8.158–8.307 | +0.63% | 5/8 |
