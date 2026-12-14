# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The scan engine uses AVX2 for eligible greedy choices on the main model. The proposal sampler retains its own score distribution. Fit and subspace variants share a vocabulary tile between two verification columns and rescore possible winners. Hybrid first tries token lookup, then the model's neural prediction head.

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.661 | 1.286 | 1.286 | 1.344 | Paris |
| cpu-fit | 0.799 | 1.412 | 1.412 | 1.466 | Paris |
| cpu-auto | 0.774 | 1.663 | 1.663 | 1.798 | Paris |
| cpu-scan | 0.761 | 1.627 | 1.627 | 1.765 | Paris |
| cpu-scan-fit | 0.737 | 1.598 | 1.598 | 1.768 | Paris |
| cpu-hybrid | 0.777 | 1.714 | 1.714 | 1.851 | Paris |
| cpu-hybrid-fit | 0.771 | 1.711 | 1.711 | 1.883 | Paris |
| cuda | 6.887 | 7.148 | 7.148 | 7.216 | Paris |

| Tokens in → out | cpu end s | cpu-fit end s | cpu-auto end s | cpu-scan end s | cpu-scan-fit end s | cpu-hybrid end s | cpu-hybrid-fit end s | cuda end s | cpu / cpu-fit | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.243 | 2.929 | 2.629 | 2.628 | 2.697 | 2.704 | 2.669 | 0.469 | 1.11× | 6.92× | 3/3 |
| 21 code → 96 | 4.782 | 4.259 | 2.969 | 2.958 | 2.866 | 2.902 | 2.799 | 0.676 | 1.12× | 7.07× | 3/3 |
| 88 copy → 48 | 2.728 | 2.529 | 1.702 | 1.647 | 1.662 | 1.070 | 1.014 | 0.362 | 1.08× | 7.53× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 257.9 | 257.9 | 45.3 | 58.2 | 65.0 | 21.10 | 3.243 | 3.222–3.686 | — |
| cpu-fit | 32 → 64 | 251.1 | 251.1 | 41.7 | 46.4 | 59.7 | 23.53 | 2.929 | 2.907–3.439 | 3/3 |
| cpu-auto | 32 → 64 | 250.3 | 250.3 | 0.0 | 103.5 | 115.6 | 26.49 | 2.629 | 2.531–3.052 | 3/3 |
| cpu-scan | 32 → 64 | 257.7 | 257.7 | 0.0 | 96.6 | 142.8 | 26.59 | 2.628 | 2.559–3.090 | 3/3 |
| cpu-scan-fit | 32 → 64 | 321.2 | 321.2 | 0.0 | 102.8 | 155.8 | 26.52 | 2.697 | 2.538–2.957 | 3/3 |
| cpu-hybrid | 32 → 64 | 258.0 | 258.0 | 0.0 | 101.2 | 213.2 | 25.75 | 2.704 | 2.681–3.224 | 3/3 |
| cpu-hybrid-fit | 32 → 64 | 249.9 | 249.9 | 0.0 | 93.2 | 224.2 | 26.05 | 2.669 | 2.627–3.124 | 3/3 |
| cuda | 32 → 64 | 40.7 | 40.7 | 6.7 | 6.9 | 20.3 | 145.38 | 0.469 | 0.464–0.559 | 0/3 |
| cpu | 21 code → 96 | 204.7 | 204.7 | 46.3 | 54.4 | 59.1 | 20.76 | 4.782 | 4.565–4.925 | — |
| cpu-fit | 21 code → 96 | 180.2 | 180.2 | 41.7 | 49.0 | 65.7 | 23.22 | 4.259 | 4.195–4.660 | 3/3 |
| cpu-auto | 21 code → 96 | 219.7 | 219.7 | 0.0 | 97.2 | 165.8 | 34.55 | 2.969 | 2.813–3.279 | 3/3 |
| cpu-scan | 21 code → 96 | 194.1 | 194.1 | 0.0 | 97.8 | 159.0 | 34.31 | 2.958 | 2.842–3.141 | 3/3 |
| cpu-scan-fit | 21 code → 96 | 206.6 | 206.6 | 0.0 | 93.4 | 181.4 | 35.51 | 2.866 | 2.860–3.087 | 3/3 |
| cpu-hybrid | 21 code → 96 | 195.0 | 195.0 | 0.0 | 94.9 | 157.3 | 35.10 | 2.902 | 2.871–3.107 | 3/3 |
| cpu-hybrid-fit | 21 code → 96 | 177.5 | 177.5 | 0.0 | 98.6 | 117.3 | 36.24 | 2.799 | 2.719–3.044 | 3/3 |
| cuda | 21 code → 96 | 35.8 | 35.8 | 6.7 | 6.9 | 22.4 | 146.20 | 0.676 | 0.675–0.696 | 0/3 |
| cpu | 88 copy → 48 | 521.9 | 521.9 | 45.9 | 51.0 | 54.8 | 21.19 | 2.728 | 2.685–2.840 | — |
| cpu-fit | 88 copy → 48 | 537.8 | 537.8 | 41.7 | 46.5 | 56.9 | 23.21 | 2.529 | 2.522–2.627 | 3/3 |
| cpu-auto | 88 copy → 48 | 556.3 | 556.3 | 0.0 | 96.3 | 106.9 | 41.02 | 1.702 | 1.639–1.751 | 3/3 |
| cpu-scan | 88 copy → 48 | 547.7 | 547.7 | 0.0 | 93.9 | 103.3 | 42.59 | 1.647 | 1.627–1.710 | 3/3 |
| cpu-scan-fit | 88 copy → 48 | 541.8 | 541.8 | 0.0 | 91.9 | 124.8 | 40.79 | 1.662 | 1.595–1.741 | 3/3 |
| cpu-hybrid | 88 copy → 48 | 555.2 | 555.2 | 0.0 | 93.9 | 271.4 | 91.50 | 1.070 | 1.001–1.131 | 3/3 |
| cpu-hybrid-fit | 88 copy → 48 | 525.3 | 525.3 | 0.0 | 90.8 | 273.5 | 93.89 | 1.014 | 1.014–1.066 | 3/3 |
| cuda | 88 copy → 48 | 34.9 | 34.9 | 6.7 | 7.0 | 21.5 | 143.61 | 0.362 | 0.360–0.367 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-auto | 32 → 64 | 111 | 225 | 49.3% | 3/3 | +18.9% |
| cpu-auto | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +37.9% |
| cpu-auto | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +37.6% |
| cpu-scan | 32 → 64 | 111 | 225 | 49.3% | 3/3 | +19.0% |
| cpu-scan | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +38.1% |
| cpu-scan | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +39.6% |
| cpu-scan-fit | 32 → 64 | 111 | 225 | 49.3% | 3/3 | +16.9% |
| cpu-scan-fit | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +40.1% |
| cpu-scan-fit | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +39.1% |
| cpu-hybrid | 32 → 64 | 108 | 252 | 42.9% | 3/3 | +16.6% |
| cpu-hybrid | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +39.3% |
| cpu-hybrid | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +60.8% |
| cpu-hybrid-fit | 32 → 64 | 108 | 252 | 42.9% | 3/3 | +17.7% |
| cpu-hybrid-fit | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +41.5% |
| cpu-hybrid-fit | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +62.8% |

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.318 | 1.822 | 4.279 | 4.395 | Paris |
| cpu-fit | 0.336 | 1.751 | 4.117 | 4.243 | Paris |
| cpu-auto | 0.551 | 2.648 | 4.621 | 4.774 | Paris |
| cpu-scan | 0.528 | 2.169 | 4.084 | 4.259 | Paris |
| cpu-scan-fit | 0.574 | 2.340 | 4.457 | 4.629 | Paris |
| cpu-hybrid | 0.608 | 2.660 | 4.645 | 4.796 | Paris |
| cpu-hybrid-fit | 0.651 | 2.923 | 4.908 | 5.079 | Paris |
| cuda | 6.702 | 6.840 | 7.164 | 7.180 | Paris |

| Tokens in → out | cpu end s | cpu-fit end s | cpu-auto end s | cpu-scan end s | cpu-scan-fit end s | cpu-hybrid end s | cpu-hybrid-fit end s | cuda end s | cpu / cpu-fit | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.858 | 3.645 | 4.035 | 3.997 | 4.195 | 4.077 | 4.159 | 0.561 | 1.06× | 6.88× | 3/3 |
| 26 code → 96 | 5.390 | 5.090 | 3.658 | 3.491 | 3.474 | 3.522 | 3.534 | 0.798 | 1.06× | 6.76× | 3/3 |
| 92 copy → 48 | 3.366 | 3.333 | 2.400 | 2.412 | 2.422 | 1.761 | 1.690 | 0.442 | 1.01× | 7.61× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 484.8 | 484.8 | 51.1 | 58.3 | 64.1 | 18.85 | 3.858 | 3.710–3.972 | — |
| cpu-fit | 32 → 64 | 435.1 | 435.1 | 48.8 | 55.4 | 58.8 | 19.76 | 3.645 | 3.535–3.813 | 3/3 |
| cpu-auto | 32 → 64 | 450.0 | 450.0 | 0.0 | 147.2 | 171.8 | 17.57 | 4.035 | 4.000–4.274 | 3/3 |
| cpu-scan | 32 → 64 | 431.8 | 431.8 | 0.0 | 147.2 | 168.1 | 17.61 | 3.997 | 3.993–4.359 | 3/3 |
| cpu-scan-fit | 32 → 64 | 466.5 | 466.5 | 0.0 | 158.8 | 183.2 | 16.87 | 4.195 | 4.083–4.346 | 3/3 |
| cpu-hybrid | 32 → 64 | 489.5 | 489.5 | 0.0 | 144.9 | 292.6 | 17.21 | 4.077 | 4.049–4.383 | 3/3 |
| cpu-hybrid-fit | 32 → 64 | 417.6 | 417.6 | 0.0 | 159.4 | 295.7 | 17.00 | 4.159 | 4.080–4.338 | 3/3 |
| cuda | 32 → 64 | 56.3 | 56.3 | 7.7 | 7.9 | 21.6 | 125.58 | 0.561 | 0.555–0.576 | 0/3 |
| cpu | 26 code → 96 | 379.5 | 486.2 | 51.1 | 57.9 | 72.3 | 18.96 | 5.390 | 5.254–5.614 | — |
| cpu-fit | 26 code → 96 | 366.3 | 467.1 | 48.8 | 56.5 | 66.6 | 20.07 | 5.090 | 5.070–5.264 | 3/3 |
| cpu-auto | 26 code → 96 | 414.8 | 558.4 | 0.0 | 155.3 | 208.6 | 29.00 | 3.658 | 3.638–3.777 | 3/3 |
| cpu-scan | 26 code → 96 | 363.6 | 499.3 | 0.0 | 147.0 | 182.5 | 30.34 | 3.491 | 3.491–3.875 | 3/3 |
| cpu-scan-fit | 26 code → 96 | 354.9 | 496.1 | 0.0 | 145.0 | 198.3 | 30.46 | 3.474 | 3.452–3.768 | 3/3 |
| cpu-hybrid | 26 code → 96 | 375.8 | 512.4 | 0.0 | 149.8 | 170.8 | 30.20 | 3.522 | 3.492–3.641 | 3/3 |
| cpu-hybrid-fit | 26 code → 96 | 406.7 | 546.5 | 0.0 | 147.3 | 176.2 | 30.38 | 3.534 | 3.487–3.740 | 3/3 |
| cuda | 26 code → 96 | 50.7 | 79.8 | 7.7 | 7.9 | 20.2 | 127.43 | 0.798 | 0.795–0.810 | 3/3 |
| cpu | 92 copy → 48 | 908.1 | 908.1 | 51.4 | 57.1 | 63.5 | 19.13 | 3.366 | 3.339–3.376 | — |
| cpu-fit | 92 copy → 48 | 916.2 | 916.2 | 49.3 | 55.9 | 67.4 | 19.67 | 3.333 | 3.245–3.356 | 3/3 |
| cpu-auto | 92 copy → 48 | 937.5 | 937.5 | 0.0 | 161.7 | 174.1 | 31.37 | 2.400 | 2.376–2.453 | 3/3 |
| cpu-scan | 92 copy → 48 | 942.0 | 942.0 | 0.0 | 150.1 | 162.0 | 31.93 | 2.412 | 2.366–2.426 | 3/3 |
| cpu-scan-fit | 92 copy → 48 | 947.9 | 947.9 | 0.0 | 146.6 | 158.8 | 32.94 | 2.422 | 2.354–2.428 | 3/3 |
| cpu-hybrid | 92 copy → 48 | 970.0 | 970.0 | 0.0 | 152.0 | 329.0 | 59.52 | 1.761 | 1.667–1.770 | 3/3 |
| cpu-hybrid-fit | 92 copy → 48 | 920.7 | 920.7 | 0.0 | 147.0 | 323.7 | 61.14 | 1.690 | 1.643–1.799 | 3/3 |
| cuda | 92 copy → 48 | 68.7 | 68.7 | 7.7 | 7.9 | 19.2 | 125.32 | 0.442 | 0.442–0.448 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-auto | 32 → 64 | 111 | 300 | 37.0% | 3/3 | -4.6% |
| cpu-auto | 26 code → 96 | 219 | 255 | 85.9% | 3/3 | +32.1% |
| cpu-auto | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +28.7% |
| cpu-scan | 32 → 64 | 111 | 300 | 37.0% | 3/3 | -3.6% |
| cpu-scan | 26 code → 96 | 219 | 255 | 85.9% | 3/3 | +35.2% |
| cpu-scan | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +28.3% |
| cpu-scan-fit | 32 → 64 | 111 | 300 | 37.0% | 3/3 | -8.7% |
| cpu-scan-fit | 26 code → 96 | 219 | 255 | 85.9% | 3/3 | +35.6% |
| cpu-scan-fit | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +28.1% |
| cpu-hybrid | 32 → 64 | 111 | 291 | 38.1% | 3/3 | -5.7% |
| cpu-hybrid | 26 code → 96 | 219 | 255 | 85.9% | 3/3 | +34.7% |
| cpu-hybrid | 92 copy → 48 | 132 | 132 | 100.0% | 3/3 | +47.7% |
| cpu-hybrid-fit | 32 → 64 | 111 | 291 | 38.1% | 3/3 | -7.8% |
| cpu-hybrid-fit | 26 code → 96 | 219 | 255 | 85.9% | 3/3 | +34.4% |
| cpu-hybrid-fit | 92 copy → 48 | 132 | 132 | 100.0% | 3/3 | +49.8% |
