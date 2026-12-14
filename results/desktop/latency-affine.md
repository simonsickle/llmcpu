# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

CPU-exact uses the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

The affine estimate uses four possible values per group position. Each group of 32 coefficients uses ten bytes including the shared offset encoded in the step. The sign variant tests uncertain rows with a one-bit residual before reading full weights. See [two-bit bounds](matrix-methods.md#encoding-the-intercept-in-the-scale).

Sign uses fitted three-bit estimates. Sign-mixed starts with the mixed estimates. Both read one additional bit per coordinate only for rows that survive the first bound. A second bound selects rows for the original dot product. These runs require greedy decoding. See [residual bound checks](screen-sign.md).

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.837 | 1.460 | 1.460 | 1.635 | Paris |
| cpu-pack-fit | 0.695 | 1.285 | 1.285 | 1.370 | Paris |
| cpu-pack-sign | 0.669 | 1.248 | 1.248 | 1.343 | Paris |
| cpu-pack-affine | 0.756 | 1.335 | 1.335 | 1.421 | Paris |
| cpu-pack-affine-sign | 0.854 | 1.421 | 1.421 | 1.503 | Paris |
| cuda | 8.805 | 8.954 | 8.954 | 8.980 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-fit end s | cpu-pack-sign end s | cpu-pack-affine end s | cpu-pack-affine-sign end s | cuda end s | cpu-exact / cpu-pack-fit | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 0.912 | 0.856 | 0.889 | 0.914 | 0.862 | 0.151 | 1.06× | 3/3 |
| 32 → 128 | 6.239 | 5.514 | 5.655 | 6.060 | 5.556 | 0.888 | 1.13× | 3/3 |
| 512 → 16 | 3.258 | 3.093 | 3.258 | 3.030 | 2.966 | 0.171 | 1.05× | 3/3 |
| 512 → 128 | 8.208 | 7.844 | 7.849 | 8.090 | 7.606 | 0.937 | 1.05× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 243.5 | 243.5 | 43.9 | 50.0 | 50.0 | 22.46 | 0.912 | 0.897–1.208 | — |
| cpu-pack-fit | 32 → 16 | 227.1 | 227.1 | 41.2 | 54.6 | 54.6 | 23.84 | 0.856 | 0.853–1.157 | 3/3 |
| cpu-pack-sign | 32 → 16 | 251.3 | 251.3 | 40.6 | 58.9 | 58.9 | 23.54 | 0.889 | 0.857–1.230 | 3/3 |
| cpu-pack-affine | 32 → 16 | 241.1 | 241.1 | 44.9 | 50.2 | 50.2 | 22.29 | 0.914 | 0.908–1.256 | 3/3 |
| cpu-pack-affine-sign | 32 → 16 | 236.6 | 236.6 | 41.5 | 46.4 | 46.4 | 23.94 | 0.862 | 0.855–1.178 | 3/3 |
| cuda | 32 → 16 | 33.5 | 33.5 | 6.9 | 21.0 | 21.0 | 127.89 | 0.151 | 0.146–0.154 | 3/3 |
| cpu-exact | 32 → 128 | 236.8 | 236.8 | 44.1 | 52.0 | 64.3 | 22.00 | 6.239 | 5.963–6.359 | — |
| cpu-pack-fit | 32 → 128 | 239.4 | 239.4 | 41.0 | 45.4 | 49.6 | 24.07 | 5.514 | 5.506–5.927 | 3/3 |
| cpu-pack-sign | 32 → 128 | 248.5 | 248.5 | 40.8 | 50.8 | 91.3 | 23.49 | 5.655 | 5.440–5.922 | 3/3 |
| cpu-pack-affine | 32 → 128 | 265.9 | 265.9 | 45.1 | 52.0 | 67.3 | 21.92 | 6.060 | 5.993–6.359 | 3/3 |
| cpu-pack-affine-sign | 32 → 128 | 234.1 | 234.1 | 41.1 | 47.6 | 83.9 | 23.84 | 5.556 | 5.541–5.932 | 3/3 |
| cuda | 32 → 128 | 28.8 | 28.8 | 6.7 | 6.8 | 22.0 | 147.83 | 0.888 | 0.883–0.910 | 0/3 |
| cpu-exact | 512 → 16 | 2504.0 | 2504.0 | 46.0 | 56.8 | 56.8 | 21.16 | 3.258 | 3.167–3.292 | — |
| cpu-pack-fit | 512 → 16 | 2460.4 | 2460.4 | 41.6 | 46.0 | 46.0 | 23.68 | 3.093 | 3.092–3.526 | 3/3 |
| cpu-pack-sign | 512 → 16 | 2619.3 | 2619.3 | 42.0 | 49.4 | 49.4 | 23.14 | 3.258 | 2.927–3.433 | 3/3 |
| cpu-pack-affine | 512 → 16 | 2352.8 | 2352.8 | 45.8 | 50.0 | 50.0 | 22.18 | 3.030 | 2.980–3.318 | 3/3 |
| cpu-pack-affine-sign | 512 → 16 | 2333.0 | 2333.0 | 41.7 | 48.1 | 48.1 | 23.70 | 2.966 | 2.865–3.270 | 3/3 |
| cuda | 512 → 16 | 62.9 | 62.9 | 6.7 | 13.8 | 13.8 | 139.35 | 0.171 | 0.171–0.194 | 3/3 |
| cpu-exact | 512 → 128 | 2288.0 | 2288.0 | 45.1 | 52.7 | 62.8 | 21.55 | 8.208 | 8.142–8.376 | — |
| cpu-pack-fit | 512 → 128 | 2433.4 | 2433.4 | 41.6 | 47.6 | 68.9 | 23.48 | 7.844 | 7.613–8.223 | 3/3 |
| cpu-pack-sign | 512 → 128 | 2430.1 | 2430.1 | 41.7 | 47.5 | 88.9 | 23.48 | 7.849 | 7.838–7.856 | 3/3 |
| cpu-pack-affine | 512 → 128 | 2347.6 | 2347.6 | 44.8 | 51.8 | 61.3 | 22.25 | 8.090 | 7.891–8.204 | 3/3 |
| cpu-pack-affine-sign | 512 → 128 | 2200.6 | 2200.6 | 41.6 | 46.7 | 50.3 | 23.70 | 7.606 | 7.530–7.628 | 3/3 |
| cuda | 512 → 128 | 64.1 | 64.1 | 6.7 | 6.9 | 13.8 | 147.43 | 0.937 | 0.923–0.937 | 0/3 |

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.397 | 24.912 | 27.601 | 27.794 | Paris |
| cpu-pack-fit | 0.388 | 1.664 | 3.895 | 4.016 | Paris |
| cpu-pack-sign | 0.369 | 1.761 | 4.007 | 4.132 | Paris |
| cpu-pack-affine | 0.373 | 1.646 | 3.914 | 4.027 | Paris |
| cpu-pack-affine-sign | 0.374 | 2.006 | 4.236 | 4.344 | Paris |
| cuda | 7.054 | 7.304 | 7.631 | 7.646 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-fit end s | cpu-pack-sign end s | cpu-pack-affine end s | cpu-pack-affine-sign end s | cuda end s | cpu-exact / cpu-pack-fit | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 1.180 | 1.149 | 1.141 | 1.167 | 1.161 | 0.190 | 1.03× | 3/3 |
| 32 → 128 | 6.809 | 6.583 | 6.519 | 7.062 | 6.678 | 1.059 | 1.03× | 3/3 |
| 512 → 16 | 4.430 | 4.471 | 4.232 | 4.346 | 4.117 | 0.243 | 0.99× | 3/3 |
| 512 → 128 | 10.232 | 9.989 | 10.020 | 10.351 | 10.025 | 1.134 | 1.02× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 414.1 | 414.1 | 49.8 | 57.8 | 57.8 | 19.60 | 1.180 | 1.156–1.567 | — |
| cpu-pack-fit | 32 → 16 | 432.9 | 432.9 | 46.9 | 65.8 | 65.8 | 20.23 | 1.149 | 1.144–1.333 | 3/3 |
| cpu-pack-sign | 32 → 16 | 410.6 | 410.6 | 46.8 | 59.7 | 59.7 | 20.54 | 1.141 | 1.112–1.319 | 3/3 |
| cpu-pack-affine | 32 → 16 | 404.8 | 404.8 | 49.1 | 74.8 | 74.8 | 19.69 | 1.167 | 1.155–1.321 | 3/3 |
| cpu-pack-affine-sign | 32 → 16 | 401.2 | 401.2 | 47.5 | 68.7 | 68.7 | 19.82 | 1.161 | 1.151–1.316 | 3/3 |
| cuda | 32 → 16 | 52.4 | 52.4 | 7.8 | 27.3 | 27.3 | 109.55 | 0.190 | 0.189–0.194 | 0/3 |
| cpu-exact | 32 → 128 | 409.3 | 409.3 | 49.4 | 55.3 | 69.2 | 19.83 | 6.809 | 6.758–6.943 | — |
| cpu-pack-fit | 32 → 128 | 416.9 | 416.9 | 47.5 | 54.0 | 74.6 | 20.60 | 6.583 | 6.514–6.654 | 3/3 |
| cpu-pack-sign | 32 → 128 | 409.3 | 409.3 | 47.0 | 54.0 | 68.6 | 20.79 | 6.519 | 6.418–6.738 | 3/3 |
| cpu-pack-affine | 32 → 128 | 423.7 | 423.7 | 51.2 | 58.4 | 77.4 | 19.27 | 7.062 | 6.826–7.600 | 3/3 |
| cpu-pack-affine-sign | 32 → 128 | 412.6 | 412.6 | 47.3 | 56.7 | 95.4 | 20.32 | 6.678 | 6.538–6.715 | 3/3 |
| cuda | 32 → 128 | 52.0 | 52.0 | 7.8 | 7.9 | 28.1 | 126.07 | 1.059 | 1.059–1.085 | 0/3 |
| cpu-exact | 512 → 16 | 3571.3 | 3571.3 | 57.0 | 64.2 | 64.2 | 17.47 | 4.430 | 4.250–4.506 | — |
| cpu-pack-fit | 512 → 16 | 3616.0 | 3616.0 | 50.5 | 61.5 | 61.5 | 19.38 | 4.471 | 4.382–4.635 | 3/3 |
| cpu-pack-sign | 512 → 16 | 3440.8 | 3440.8 | 50.0 | 60.7 | 60.7 | 19.64 | 4.232 | 4.145–4.361 | 3/3 |
| cpu-pack-affine | 512 → 16 | 3566.6 | 3566.6 | 51.5 | 62.5 | 62.5 | 18.98 | 4.346 | 4.327–4.523 | 3/3 |
| cpu-pack-affine-sign | 512 → 16 | 3358.4 | 3358.4 | 49.8 | 60.3 | 60.3 | 19.72 | 4.117 | 4.093–4.205 | 3/3 |
| cuda | 512 → 16 | 113.2 | 113.2 | 7.8 | 19.9 | 19.9 | 113.69 | 0.243 | 0.243–0.246 | 3/3 |
| cpu-exact | 512 → 128 | 3427.6 | 3427.6 | 52.1 | 58.7 | 101.9 | 18.67 | 10.232 | 10.221–10.377 | — |
| cpu-pack-fit | 512 → 128 | 3439.0 | 3439.0 | 50.3 | 57.6 | 64.9 | 19.45 | 9.989 | 9.889–10.095 | 3/3 |
| cpu-pack-sign | 512 → 128 | 3429.6 | 3429.6 | 50.1 | 61.0 | 70.5 | 19.27 | 10.020 | 10.014–10.059 | 3/3 |
| cpu-pack-affine | 512 → 128 | 3620.3 | 3620.3 | 53.0 | 61.2 | 66.7 | 18.87 | 10.351 | 10.025–10.844 | 3/3 |
| cpu-pack-affine-sign | 512 → 128 | 3495.8 | 3495.8 | 50.8 | 59.5 | 69.2 | 19.20 | 10.025 | 9.978–10.219 | 3/3 |
| cuda | 512 → 128 | 110.3 | 110.3 | 7.9 | 8.1 | 20.4 | 124.88 | 1.134 | 1.123–1.148 | 0/3 |
