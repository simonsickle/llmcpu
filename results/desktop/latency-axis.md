# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

CPU-exact uses the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

The affine estimate uses four possible values per group position. Each group of 32 coefficients uses ten bytes including the shared offset encoded in the step. The sign variant tests uncertain rows with a one-bit residual before reading full weights. See [two-bit bounds](matrix-methods.md#encoding-the-intercept-in-the-scale).

Axis splits off a rank-one component before fitting the two-bit codes. It spends two extra bytes per row and one shared float vector per matrix. The [checks on identical inputs](screen-axis.md) include this correction.

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.746 | 1.335 | 1.335 | 1.417 | Paris |
| cpu-pack-fit | 0.750 | 1.328 | 1.328 | 1.407 | Paris |
| cpu-pack-axis | 0.964 | 1.562 | 1.562 | 1.646 | Paris |
| cpu-pack-axis-sign | 0.782 | 1.371 | 1.371 | 1.452 | Paris |
| cuda | 6.737 | 6.889 | 6.889 | 6.904 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-fit end s | cpu-pack-axis end s | cpu-pack-axis-sign end s | cuda end s | cpu-exact / cpu-pack-fit | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 0.968 | 0.913 | 0.948 | 0.933 | 0.148 | 1.06× | 3/3 |
| 32 → 128 | 5.998 | 5.503 | 5.890 | 5.518 | 0.889 | 1.09× | 3/3 |
| 512 → 16 | 3.050 | 2.855 | 3.263 | 2.912 | 0.175 | 1.07× | 3/3 |
| 512 → 128 | 8.060 | 7.580 | 7.902 | 7.680 | 0.924 | 1.06× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 276.8 | 276.8 | 46.7 | 53.1 | 21.72 | 0.968 | 0.955–1.219 | — |
| cpu-pack-fit | 32 → 16 | 308.2 | 308.2 | 40.4 | 43.2 | 24.54 | 0.913 | 0.844–1.204 | 3/3 |
| cpu-pack-axis | 32 → 16 | 265.4 | 265.4 | 44.8 | 53.8 | 21.43 | 0.948 | 0.927–1.182 | 3/3 |
| cpu-pack-axis-sign | 32 → 16 | 264.2 | 264.2 | 42.7 | 50.0 | 22.43 | 0.933 | 0.876–1.185 | 3/3 |
| cuda | 32 → 16 | 34.1 | 34.1 | 6.7 | 21.4 | 130.09 | 0.148 | 0.147–0.202 | 3/3 |
| cpu-exact | 32 → 128 | 254.9 | 254.9 | 43.9 | 52.3 | 22.14 | 5.998 | 5.891–6.355 | — |
| cpu-pack-fit | 32 → 128 | 240.6 | 240.6 | 40.4 | 47.0 | 24.14 | 5.503 | 5.474–5.785 | 3/3 |
| cpu-pack-axis | 32 → 128 | 243.7 | 243.7 | 43.8 | 51.6 | 22.45 | 5.890 | 5.799–6.123 | 3/3 |
| cpu-pack-axis-sign | 32 → 128 | 237.8 | 237.8 | 40.9 | 46.6 | 24.05 | 5.518 | 5.499–5.912 | 3/3 |
| cuda | 32 → 128 | 31.4 | 31.4 | 6.6 | 6.8 | 147.91 | 0.889 | 0.887–0.895 | 0/3 |
| cpu-exact | 512 → 16 | 2314.2 | 2314.2 | 44.6 | 54.4 | 21.97 | 3.050 | 2.884–3.251 | — |
| cpu-pack-fit | 512 → 16 | 2235.2 | 2235.2 | 41.8 | 46.5 | 23.76 | 2.855 | 2.837–3.308 | 3/3 |
| cpu-pack-axis | 512 → 16 | 2595.7 | 2595.7 | 44.7 | 48.4 | 22.50 | 3.263 | 2.893–3.307 | 3/3 |
| cpu-pack-axis-sign | 512 → 16 | 2207.3 | 2207.3 | 41.7 | 47.5 | 23.55 | 2.912 | 2.845–3.212 | 3/3 |
| cuda | 512 → 16 | 67.7 | 67.7 | 6.6 | 14.0 | 139.47 | 0.175 | 0.170–0.182 | 3/3 |
| cpu-exact | 512 → 128 | 2226.2 | 2226.2 | 44.9 | 53.3 | 21.73 | 8.060 | 8.034–8.230 | — |
| cpu-pack-fit | 512 → 128 | 2211.4 | 2211.4 | 41.4 | 46.6 | 23.55 | 7.580 | 7.551–7.671 | 3/3 |
| cpu-pack-axis | 512 → 128 | 2219.3 | 2219.3 | 44.2 | 51.2 | 22.32 | 7.902 | 7.879–7.911 | 3/3 |
| cpu-pack-axis-sign | 512 → 128 | 2244.6 | 2244.6 | 41.5 | 48.0 | 23.60 | 7.680 | 7.588–7.713 | 3/3 |
| cuda | 512 → 128 | 61.5 | 61.5 | 6.7 | 6.9 | 147.20 | 0.924 | 0.920–0.927 | 0/3 |

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.363 | 1.742 | 4.041 | 4.150 | Paris |
| cpu-pack-fit | 0.379 | 1.629 | 3.879 | 3.996 | Paris |
| cpu-pack-axis | 0.376 | 2.220 | 4.487 | 4.595 | Paris |
| cpu-pack-axis-sign | 0.367 | 2.075 | 4.285 | 4.391 | Paris |
| cuda | 5.926 | 6.040 | 6.275 | 6.291 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-fit end s | cpu-pack-axis end s | cpu-pack-axis-sign end s | cuda end s | cpu-exact / cpu-pack-fit | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 1.172 | 1.186 | 1.151 | 1.122 | 0.190 | 0.99× | 3/3 |
| 32 → 128 | 6.871 | 6.484 | 6.663 | 6.579 | 1.060 | 1.06× | 3/3 |
| 512 → 16 | 4.233 | 4.353 | 4.161 | 4.384 | 0.243 | 0.97× | 3/3 |
| 512 → 128 | 10.163 | 10.131 | 10.061 | 10.209 | 1.128 | 1.00× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 417.5 | 417.5 | 48.5 | 56.9 | 19.88 | 1.172 | 1.134–1.388 | — |
| cpu-pack-fit | 32 → 16 | 437.3 | 437.3 | 47.1 | 91.9 | 20.03 | 1.186 | 1.178–1.269 | 3/3 |
| cpu-pack-axis | 32 → 16 | 406.0 | 406.0 | 47.9 | 53.3 | 20.21 | 1.151 | 1.123–1.288 | 3/3 |
| cpu-pack-axis-sign | 32 → 16 | 428.7 | 428.7 | 46.1 | 53.6 | 21.07 | 1.122 | 1.109–1.303 | 3/3 |
| cuda | 32 → 16 | 52.6 | 52.6 | 7.8 | 26.7 | 110.72 | 0.190 | 0.181–0.190 | 0/3 |
| cpu-exact | 32 → 128 | 401.2 | 401.2 | 49.3 | 56.1 | 19.72 | 6.871 | 6.726–6.959 | — |
| cpu-pack-fit | 32 → 128 | 404.8 | 404.8 | 47.0 | 54.2 | 20.89 | 6.484 | 6.468–6.742 | 3/3 |
| cpu-pack-axis | 32 → 128 | 403.4 | 403.4 | 49.1 | 55.7 | 20.31 | 6.663 | 6.633–6.806 | 3/3 |
| cpu-pack-axis-sign | 32 → 128 | 406.9 | 406.9 | 47.4 | 54.3 | 20.58 | 6.579 | 6.528–6.683 | 3/3 |
| cuda | 32 → 128 | 53.8 | 53.8 | 7.8 | 7.9 | 126.23 | 1.060 | 1.053–1.061 | 0/3 |
| cpu-exact | 512 → 16 | 3438.5 | 3438.5 | 52.1 | 60.8 | 18.80 | 4.233 | 4.163–4.499 | — |
| cpu-pack-fit | 512 → 16 | 3569.3 | 3569.3 | 49.6 | 60.0 | 19.75 | 4.353 | 4.310–4.535 | 3/3 |
| cpu-pack-axis | 512 → 16 | 3385.5 | 3385.5 | 49.9 | 59.8 | 19.42 | 4.161 | 4.152–4.486 | 3/3 |
| cpu-pack-axis-sign | 512 → 16 | 3617.1 | 3617.1 | 49.4 | 64.4 | 19.58 | 4.384 | 4.152–4.422 | 3/3 |
| cuda | 512 → 16 | 112.7 | 112.7 | 7.8 | 19.4 | 115.52 | 0.243 | 0.239–0.243 | 3/3 |
| cpu-exact | 512 → 128 | 3404.1 | 3404.1 | 52.3 | 59.6 | 18.79 | 10.163 | 10.143–10.344 | — |
| cpu-pack-fit | 512 → 128 | 3580.6 | 3580.6 | 50.0 | 58.3 | 19.49 | 10.131 | 9.889–10.294 | 3/3 |
| cpu-pack-axis | 512 → 128 | 3396.8 | 3396.8 | 52.3 | 59.5 | 19.05 | 10.061 | 10.047–10.232 | 3/3 |
| cpu-pack-axis-sign | 512 → 128 | 3680.9 | 3680.9 | 50.1 | 58.9 | 19.28 | 10.209 | 10.185–10.273 | 3/3 |
| cuda | 512 → 128 | 108.7 | 108.7 | 7.9 | 8.2 | 124.55 | 1.128 | 1.124–1.131 | 0/3 |
