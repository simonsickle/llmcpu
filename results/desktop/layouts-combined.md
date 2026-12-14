# Interleaved measurements of exact CPU layouts

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

Upper omits the zero low halves of eligible FP32 weights and restores them before arithmetic. Palette and palette5 store Q8_0 and Q5_0 experts with reversible lookup tables. Palettes includes both. Compact adds upper to palette. Compact-all adds upper to both. Joint8 combines upper with one dictionary per Q8_0 expert for both coefficients and scales. Joint includes Q5_0 as well. BF12 stores BF16 high bytes with reversible lookup tables.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the uncompressed CPU layout in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 445.5 | 445.5 | 51.7 | 60.6 | 18.93 | 1.234 | 1.202–1.293 | — | — |
| 32 → 16 | cpu-compact | 436.0 | 436.0 | 49.0 | 58.8 | 19.69 | 1.203 | 1.161–1.273 | +3.36% | 6/8 |
| 32 → 16 | cpu-joint8 | 432.9 | 432.9 | 48.8 | 55.9 | 19.86 | 1.213 | 1.160–1.301 | +3.87% | 5/8 |
| 32 → 16 | cpu-joint | 449.1 | 449.1 | 49.7 | 57.7 | 19.61 | 1.198 | 1.175–1.292 | +3.16% | 6/8 |
| 32 → 128 | cpu | 445.3 | 445.3 | 51.6 | 60.0 | 18.99 | 7.160 | 7.047–7.497 | — | — |
| 32 → 128 | cpu-compact | 433.9 | 433.9 | 49.5 | 57.5 | 19.65 | 6.927 | 6.775–7.033 | +4.48% | 8/8 |
| 32 → 128 | cpu-joint8 | 433.5 | 433.5 | 49.5 | 56.8 | 19.78 | 6.861 | 6.765–6.970 | +4.28% | 8/8 |
| 32 → 128 | cpu-joint | 444.0 | 444.0 | 49.6 | 56.5 | 19.73 | 6.902 | 6.810–7.199 | +4.07% | 7/8 |
| 512 → 16 | cpu | 3551.3 | 3551.3 | 54.5 | 65.9 | 17.80 | 4.399 | 4.276–4.524 | — | — |
| 512 → 16 | cpu-compact | 3476.2 | 3476.2 | 53.1 | 60.7 | 18.20 | 4.304 | 4.243–4.412 | +0.68% | 4/8 |
| 512 → 16 | cpu-joint8 | 3478.8 | 3478.8 | 52.4 | 60.3 | 18.59 | 4.312 | 4.254–4.477 | +1.68% | 5/8 |
| 512 → 16 | cpu-joint | 3563.5 | 3563.5 | 52.5 | 59.7 | 18.76 | 4.363 | 4.276–4.663 | +0.16% | 4/8 |
| 512 → 128 | cpu | 3466.0 | 3466.0 | 54.4 | 62.5 | 17.99 | 10.582 | 10.476–10.741 | — | — |
| 512 → 128 | cpu-compact | 3578.3 | 3578.3 | 52.5 | 60.4 | 18.60 | 10.414 | 10.255–10.607 | +1.84% | 7/8 |
| 512 → 128 | cpu-joint8 | 3534.6 | 3534.6 | 52.2 | 60.0 | 18.71 | 10.356 | 10.197–10.471 | +2.42% | 8/8 |
| 512 → 128 | cpu-joint | 3466.6 | 3466.6 | 52.5 | 60.1 | 18.58 | 10.289 | 10.217–10.831 | +2.55% | 6/8 |

## qwen4

All 8 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | cpu | 257.3 | 257.3 | 44.9 | 52.7 | 21.58 | 0.949 | 0.923–1.016 | — | — |
| 32 → 16 | cpu-upper | 255.1 | 255.1 | 44.5 | 49.5 | 22.16 | 0.929 | 0.917–0.986 | +2.51% | 5/8 |
| 32 → 16 | cpu-bf12 | 253.3 | 253.3 | 44.9 | 52.5 | 21.80 | 0.935 | 0.914–1.011 | +0.92% | 6/8 |
| 32 → 16 | cpu-upper-bf12 | 247.0 | 247.0 | 43.6 | 48.0 | 22.69 | 0.911 | 0.901–0.956 | +4.77% | 8/8 |
| 32 → 128 | cpu | 268.3 | 268.3 | 45.2 | 52.7 | 21.54 | 6.152 | 6.084–6.254 | — | — |
| 32 → 128 | cpu-upper | 246.2 | 246.2 | 44.7 | 51.5 | 21.84 | 6.066 | 5.979–6.533 | +1.58% | 6/8 |
| 32 → 128 | cpu-bf12 | 266.5 | 266.5 | 44.3 | 51.1 | 22.05 | 6.036 | 5.967–6.326 | +2.06% | 7/8 |
| 32 → 128 | cpu-upper-bf12 | 249.0 | 249.0 | 43.8 | 51.0 | 22.27 | 5.964 | 5.882–6.125 | +2.70% | 8/8 |
| 512 → 16 | cpu | 2349.2 | 2349.2 | 46.2 | 52.2 | 21.23 | 3.074 | 3.000–3.141 | — | — |
| 512 → 16 | cpu-upper | 2321.3 | 2321.3 | 45.5 | 50.9 | 21.63 | 3.025 | 3.004–3.230 | +0.91% | 5/8 |
| 512 → 16 | cpu-bf12 | 2328.7 | 2328.7 | 45.2 | 52.5 | 21.45 | 3.024 | 2.984–3.325 | +0.95% | 5/8 |
| 512 → 16 | cpu-upper-bf12 | 2301.1 | 2301.1 | 44.7 | 50.3 | 22.02 | 2.991 | 2.933–3.156 | +2.20% | 7/8 |
| 512 → 128 | cpu | 2325.2 | 2325.2 | 46.3 | 53.6 | 20.95 | 8.380 | 8.324–8.762 | — | — |
| 512 → 128 | cpu-upper | 2330.1 | 2330.1 | 45.8 | 51.9 | 21.24 | 8.318 | 8.221–8.726 | +0.70% | 7/8 |
| 512 → 128 | cpu-bf12 | 2324.6 | 2324.6 | 45.4 | 51.9 | 21.50 | 8.251 | 8.155–8.392 | +1.95% | 7/8 |
| 512 → 128 | cpu-upper-bf12 | 2320.1 | 2320.1 | 44.8 | 51.4 | 21.70 | 8.159 | 8.091–8.448 | +2.89% | 7/8 |
