# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

CPU-exact uses the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Sign uses fitted three-bit estimates. Sign-mixed starts with the mixed estimates. Both read one additional bit per coordinate only for rows that survive the first bound. A second bound selects rows for the original dot product. These runs require greedy decoding. See [residual bound checks](screen-sign.md).

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

Mixed assigns three bits to eight calibrated positions in each group of 32 and two to the remaining positions. Pack-mixed adds reversible weight layouts. Both recheck every candidate with the original weights. See [mixed bound checks](screen-mixed.md).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.678 | 1.296 | 1.296 | 1.619 | Paris |
| cpu-pack-fit | 0.653 | 1.258 | 1.258 | 1.336 | Paris |
| cpu-pack-sign | 0.853 | 1.441 | 1.441 | 1.525 | Paris |
| cpu-pack-mixed | 0.765 | 1.362 | 1.362 | 1.454 | Paris |
| cpu-pack-sign-mixed | 0.822 | 1.403 | 1.403 | 1.487 | Paris |
| cuda | 8.858 | 9.017 | 9.017 | 9.036 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-fit end s | cpu-pack-sign end s | cpu-pack-mixed end s | cpu-pack-sign-mixed end s | cuda end s | cpu-exact / cpu-pack-fit | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 0.943 | 0.872 | 0.884 | 0.977 | 0.953 | 0.160 | 1.08× | 4/4 |
| 32 → 128 | 6.006 | 5.643 | 5.570 | 6.218 | 5.633 | 0.918 | 1.06× | 4/4 |
| 512 → 16 | 2.993 | 3.122 | 2.912 | 3.274 | 2.916 | 0.175 | 0.96× | 4/4 |
| 512 → 128 | 8.058 | 8.008 | 7.650 | 8.136 | 7.644 | 0.947 | 1.01× | 4/4 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 262.9 | 262.9 | 44.2 | 54.0 | 22.06 | 0.943 | 0.906–1.310 | — |
| cpu-pack-fit | 32 → 16 | 241.6 | 241.6 | 41.5 | 45.1 | 23.81 | 0.872 | 0.840–1.198 | 4/4 |
| cpu-pack-sign | 32 → 16 | 275.4 | 275.4 | 40.2 | 44.7 | 24.38 | 0.884 | 0.866–1.143 | 4/4 |
| cpu-pack-mixed | 32 → 16 | 254.2 | 254.2 | 48.6 | 54.5 | 20.61 | 0.977 | 0.957–1.291 | 4/4 |
| cpu-pack-sign-mixed | 32 → 16 | 265.0 | 265.0 | 42.3 | 54.8 | 22.13 | 0.953 | 0.872–1.207 | 4/4 |
| cuda | 32 → 16 | 37.1 | 37.1 | 7.2 | 16.9 | 127.07 | 0.160 | 0.145–0.181 | 4/4 |
| cpu-exact | 32 → 128 | 259.5 | 259.5 | 44.0 | 50.0 | 22.17 | 6.006 | 5.892–6.341 | — |
| cpu-pack-fit | 32 → 128 | 251.6 | 251.6 | 40.7 | 47.9 | 23.57 | 5.643 | 5.483–5.825 | 4/4 |
| cpu-pack-sign | 32 → 128 | 241.2 | 241.2 | 40.5 | 48.6 | 23.80 | 5.570 | 5.439–5.777 | 4/4 |
| cpu-pack-mixed | 32 → 128 | 253.9 | 253.9 | 47.1 | 51.3 | 21.28 | 6.218 | 6.197–6.584 | 4/4 |
| cpu-pack-sign-mixed | 32 → 128 | 246.7 | 246.7 | 41.0 | 48.7 | 23.58 | 5.633 | 5.554–5.969 | 4/4 |
| cuda | 32 → 128 | 36.1 | 36.1 | 6.7 | 7.3 | 145.40 | 0.918 | 0.904–0.929 | 0/4 |
| cpu-exact | 512 → 16 | 2286.3 | 2286.3 | 44.7 | 54.8 | 21.87 | 2.993 | 2.790–3.339 | — |
| cpu-pack-fit | 512 → 16 | 2471.4 | 2471.4 | 42.8 | 53.2 | 22.71 | 3.122 | 3.048–3.479 | 4/4 |
| cpu-pack-sign | 512 → 16 | 2286.2 | 2286.2 | 41.2 | 46.6 | 23.97 | 2.912 | 2.823–3.205 | 4/4 |
| cpu-pack-mixed | 512 → 16 | 2550.6 | 2550.6 | 48.0 | 57.7 | 20.36 | 3.274 | 2.972–7.207 | 4/4 |
| cpu-pack-sign-mixed | 512 → 16 | 2276.9 | 2276.9 | 42.2 | 48.4 | 23.04 | 2.916 | 2.848–3.248 | 4/4 |
| cuda | 512 → 16 | 64.1 | 64.1 | 6.8 | 14.5 | 135.23 | 0.175 | 0.173–0.195 | 4/4 |
| cpu-exact | 512 → 128 | 2201.4 | 2201.4 | 44.8 | 51.0 | 21.67 | 8.058 | 8.018–8.227 | — |
| cpu-pack-fit | 512 → 128 | 2527.1 | 2527.1 | 42.6 | 47.7 | 23.12 | 8.008 | 7.939–8.153 | 4/4 |
| cpu-pack-sign | 512 → 128 | 2270.9 | 2270.9 | 41.4 | 47.8 | 23.56 | 7.650 | 7.579–7.819 | 4/4 |
| cpu-pack-mixed | 512 → 128 | 2462.8 | 2462.8 | 44.4 | 50.4 | 22.25 | 8.136 | 7.987–9.206 | 4/4 |
| cpu-pack-sign-mixed | 512 → 128 | 2236.2 | 2236.2 | 41.8 | 47.5 | 23.44 | 7.644 | 7.598–7.816 | 4/4 |
| cuda | 512 → 128 | 63.3 | 63.3 | 6.7 | 7.4 | 143.71 | 0.947 | 0.941–1.277 | 0/4 |

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.366 | 2.363 | 5.105 | 5.285 | Paris |
| cpu-pack-fit | 0.385 | 1.715 | 3.963 | 4.084 | Paris |
| cpu-pack-sign | 0.368 | 1.712 | 3.943 | 4.069 | Paris |
| cpu-pack-mixed | 0.393 | 1.679 | 4.051 | 4.168 | Paris |
| cpu-pack-sign-mixed | 0.377 | 2.172 | 4.699 | 4.815 | Paris |
| cuda | 6.046 | 6.556 | 6.819 | 6.835 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-fit end s | cpu-pack-sign end s | cpu-pack-mixed end s | cpu-pack-sign-mixed end s | cuda end s | cpu-exact / cpu-pack-fit | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 1.205 | 1.116 | 1.142 | 1.209 | 1.205 | 0.189 | 1.08× | 4/4 |
| 32 → 128 | 6.773 | 6.584 | 6.772 | 6.778 | 6.906 | 1.051 | 1.03× | 4/4 |
| 512 → 16 | 4.274 | 4.322 | 4.430 | 4.186 | 4.343 | 0.248 | 0.99× | 4/4 |
| 512 → 128 | 10.297 | 10.065 | 10.444 | 10.193 | 10.587 | 1.127 | 1.02× | 4/4 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-fit trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 456.7 | 456.7 | 48.9 | 55.7 | 20.04 | 1.205 | 1.159–1.559 | — |
| cpu-pack-fit | 32 → 16 | 405.4 | 405.4 | 46.5 | 52.5 | 21.10 | 1.116 | 1.107–1.318 | 4/4 |
| cpu-pack-sign | 32 → 16 | 426.7 | 426.7 | 46.3 | 57.2 | 20.94 | 1.142 | 1.118–1.296 | 4/4 |
| cpu-pack-mixed | 32 → 16 | 429.6 | 429.6 | 48.3 | 77.9 | 19.54 | 1.209 | 1.136–1.408 | 4/4 |
| cpu-pack-sign-mixed | 32 → 16 | 421.4 | 421.4 | 51.1 | 55.4 | 19.59 | 1.205 | 1.168–1.352 | 4/4 |
| cuda | 32 → 16 | 61.1 | 61.1 | 7.7 | 19.4 | 116.95 | 0.189 | 0.182–0.203 | 0/4 |
| cpu-exact | 32 → 128 | 409.7 | 409.7 | 49.3 | 54.5 | 20.01 | 6.773 | 6.737–7.032 | — |
| cpu-pack-fit | 32 → 128 | 422.1 | 422.1 | 47.2 | 54.1 | 20.60 | 6.584 | 6.531–6.635 | 4/4 |
| cpu-pack-sign | 32 → 128 | 424.5 | 424.5 | 49.0 | 55.7 | 20.05 | 6.772 | 6.537–7.743 | 4/4 |
| cpu-pack-mixed | 32 → 128 | 400.4 | 400.4 | 49.8 | 56.4 | 19.90 | 6.778 | 6.704–6.893 | 4/4 |
| cpu-pack-sign-mixed | 32 → 128 | 416.1 | 416.1 | 50.3 | 55.8 | 19.56 | 6.906 | 6.857–6.961 | 4/4 |
| cuda | 32 → 128 | 54.8 | 54.8 | 7.7 | 7.9 | 127.50 | 1.051 | 1.047–1.083 | 0/4 |
| cpu-exact | 512 → 16 | 3472.9 | 3472.9 | 52.4 | 61.9 | 18.71 | 4.274 | 4.197–4.377 | — |
| cpu-pack-fit | 512 → 16 | 3533.0 | 3533.0 | 50.0 | 70.6 | 19.02 | 4.322 | 4.172–4.446 | 4/4 |
| cpu-pack-sign | 512 → 16 | 3598.4 | 3598.4 | 54.0 | 64.1 | 18.20 | 4.430 | 4.318–4.544 | 4/4 |
| cpu-pack-mixed | 512 → 16 | 3403.5 | 3403.5 | 50.4 | 60.7 | 19.39 | 4.186 | 4.148–4.388 | 4/4 |
| cpu-pack-sign-mixed | 512 → 16 | 3526.9 | 3526.9 | 53.3 | 61.8 | 18.54 | 4.343 | 4.307–4.701 | 4/4 |
| cuda | 512 → 16 | 116.4 | 116.4 | 7.9 | 20.0 | 114.40 | 0.248 | 0.243–0.256 | 4/4 |
| cpu-exact | 512 → 128 | 3478.6 | 3478.6 | 52.6 | 59.4 | 18.62 | 10.297 | 10.207–10.473 | — |
| cpu-pack-fit | 512 → 128 | 3570.7 | 3570.7 | 50.1 | 57.5 | 19.56 | 10.065 | 9.957–10.197 | 4/4 |
| cpu-pack-sign | 512 → 128 | 3518.7 | 3518.7 | 54.1 | 59.3 | 18.36 | 10.444 | 10.387–10.791 | 4/4 |
| cpu-pack-mixed | 512 → 128 | 3419.2 | 3419.2 | 52.7 | 60.2 | 18.78 | 10.193 | 10.135–10.275 | 4/4 |
| cpu-pack-sign-mixed | 512 → 128 | 3564.8 | 3564.8 | 54.5 | 60.9 | 18.16 | 10.587 | 10.512–10.621 | 4/4 |
| cuda | 512 → 128 | 108.8 | 108.8 | 7.9 | 8.1 | 124.93 | 1.127 | 1.125–1.142 | 0/4 |
