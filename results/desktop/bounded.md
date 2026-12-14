# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

CPU-exact uses the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. The CPU still produces every vocabulary score.

Subspace uses a three-bit search matrix with eight calibrated directions. Pack-screen3 and pack-subspace combine the corresponding search with reversible layouts. Every screened result omits rows and is restricted to greedy decoding.

Screen and fast-screen use four bits. Screen3 uses three. Each estimates which rows qualify for scoring with the original weights. See the [same-input bound checks](screen.md). Its one-time preparation and disk space are separate from request times.

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.309 | 1.846 | 4.319 | 4.431 | Paris |
| cpu-exact | 0.376 | 24.930 | 27.527 | 27.694 | Paris |
| cpu-screen3 | 0.358 | 1.826 | 4.180 | 4.292 | Paris |
| cpu-subspace | 0.350 | 1.800 | 4.155 | 4.271 | Paris |
| cpu-pack-screen3 | 0.402 | 2.069 | 4.297 | 4.404 | Paris |
| cpu-pack-subspace | 0.376 | 1.597 | 3.851 | 3.962 | Paris |
| cuda | 6.759 | 6.893 | 7.133 | 7.148 | Paris |

| Tokens in → out | cpu end s | cpu-exact end s | cpu-screen3 end s | cpu-subspace end s | cpu-pack-screen3 end s | cpu-pack-subspace end s | cuda end s | cpu / cpu-exact | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 1.212 | 1.159 | 1.179 | 1.184 | 1.138 | 1.149 | 0.187 | 1.05× | 6.47× | 3/3 |
| 32 → 128 | 7.162 | 6.830 | 6.850 | 6.902 | 6.574 | 6.571 | 1.059 | 1.05× | 6.76× | 3/3 |
| 512 → 16 | 4.436 | 4.302 | 4.375 | 4.370 | 4.473 | 4.304 | 0.257 | 1.03× | 17.26× | 3/3 |
| 512 → 128 | 10.536 | 10.184 | 10.145 | 10.296 | 10.121 | 9.880 | 1.130 | 1.03× | 9.33× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-exact trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 16 | 437.0 | 437.0 | 51.1 | 55.9 | 19.36 | 1.212 | 1.189–1.379 | — |
| cpu-exact | 32 → 16 | 407.9 | 407.9 | 49.3 | 54.9 | 19.97 | 1.159 | 1.127–1.553 | 3/3 |
| cpu-screen3 | 32 → 16 | 434.0 | 434.0 | 48.4 | 56.3 | 20.09 | 1.179 | 1.167–1.378 | 3/3 |
| cpu-subspace | 32 → 16 | 450.6 | 450.6 | 48.6 | 51.6 | 20.46 | 1.184 | 1.151–1.356 | 3/3 |
| cpu-pack-screen3 | 32 → 16 | 425.3 | 425.3 | 47.5 | 54.7 | 20.53 | 1.138 | 1.138–1.290 | 3/3 |
| cpu-pack-subspace | 32 → 16 | 437.0 | 437.0 | 46.4 | 51.7 | 21.08 | 1.149 | 1.111–1.302 | 3/3 |
| cuda | 32 → 16 | 52.2 | 52.2 | 7.8 | 24.6 | 112.30 | 0.187 | 0.182–0.193 | 0/3 |
| cpu | 32 → 128 | 425.1 | 425.1 | 51.4 | 59.6 | 18.85 | 7.162 | 7.051–7.232 | — |
| cpu-exact | 32 → 128 | 399.6 | 399.6 | 49.2 | 57.9 | 19.74 | 6.830 | 6.750–7.087 | 3/3 |
| cpu-screen3 | 32 → 128 | 430.4 | 430.4 | 49.5 | 55.7 | 19.79 | 6.850 | 6.791–7.042 | 3/3 |
| cpu-subspace | 32 → 128 | 432.9 | 432.9 | 49.4 | 56.3 | 19.69 | 6.902 | 6.763–6.925 | 3/3 |
| cpu-pack-screen3 | 32 → 128 | 418.6 | 418.6 | 47.7 | 54.6 | 20.63 | 6.574 | 6.520–6.613 | 3/3 |
| cpu-pack-subspace | 32 → 128 | 406.9 | 406.9 | 47.3 | 53.4 | 20.68 | 6.571 | 6.549–6.578 | 3/3 |
| cuda | 32 → 128 | 53.2 | 53.2 | 7.8 | 8.0 | 126.06 | 1.059 | 1.059–1.062 | 0/3 |
| cpu | 512 → 16 | 3611.8 | 3611.8 | 54.3 | 60.4 | 18.12 | 4.436 | 4.240–6.122 | — |
| cpu-exact | 512 → 16 | 3487.5 | 3487.5 | 53.0 | 60.1 | 18.42 | 4.302 | 4.186–4.583 | 3/3 |
| cpu-screen3 | 512 → 16 | 3557.2 | 3557.2 | 52.0 | 58.6 | 18.73 | 4.375 | 4.225–4.402 | 3/3 |
| cpu-subspace | 512 → 16 | 3579.5 | 3579.5 | 52.2 | 59.1 | 18.75 | 4.370 | 4.265–4.440 | 3/3 |
| cpu-pack-screen3 | 512 → 16 | 3701.4 | 3701.4 | 50.6 | 56.5 | 19.51 | 4.473 | 4.226–4.581 | 3/3 |
| cpu-pack-subspace | 512 → 16 | 3498.4 | 3498.4 | 50.9 | 57.2 | 19.04 | 4.304 | 4.233–4.363 | 3/3 |
| cuda | 512 → 16 | 126.3 | 126.3 | 7.8 | 19.3 | 114.92 | 0.257 | 0.238–0.264 | 3/3 |
| cpu | 512 → 128 | 3434.8 | 3434.8 | 54.2 | 61.5 | 18.01 | 10.536 | 10.467–10.668 | — |
| cpu-exact | 512 → 128 | 3380.5 | 3380.5 | 52.1 | 59.6 | 18.84 | 10.184 | 10.113–10.193 | 3/3 |
| cpu-screen3 | 512 → 128 | 3402.9 | 3402.9 | 52.5 | 58.5 | 18.79 | 10.145 | 10.111–10.350 | 3/3 |
| cpu-subspace | 512 → 128 | 3437.2 | 3437.2 | 52.5 | 59.3 | 18.59 | 10.296 | 10.252–10.297 | 3/3 |
| cpu-pack-screen3 | 512 → 128 | 3500.0 | 3500.0 | 50.9 | 57.7 | 19.20 | 10.121 | 10.008–10.149 | 3/3 |
| cpu-pack-subspace | 512 → 128 | 3396.9 | 3396.9 | 50.0 | 56.3 | 19.65 | 9.880 | 9.861–9.909 | 3/3 |
| cuda | 512 → 128 | 108.5 | 108.5 | 7.9 | 8.1 | 124.36 | 1.130 | 1.128–1.134 | 0/3 |

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.710 | 1.559 | 1.559 | 1.621 | Paris |
| cpu-exact | 0.879 | 1.533 | 1.533 | 1.696 | Paris |
| cpu-screen3 | 0.676 | 1.263 | 1.263 | 1.319 | Paris |
| cpu-subspace | 0.692 | 1.268 | 1.268 | 1.323 | Paris |
| cpu-pack-screen3 | 0.888 | 1.580 | 1.580 | 1.662 | Paris |
| cpu-pack-subspace | 1.006 | 1.581 | 1.581 | 1.663 | Paris |
| cuda | 8.884 | 9.113 | 9.113 | 9.134 | Paris |

| Tokens in → out | cpu end s | cpu-exact end s | cpu-screen3 end s | cpu-subspace end s | cpu-pack-screen3 end s | cpu-pack-subspace end s | cuda end s | cpu / cpu-exact | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 0.997 | 0.919 | 0.906 | 0.877 | 0.885 | 0.887 | 0.162 | 1.08× | 6.15× | 3/3 |
| 32 → 128 | 6.171 | 6.035 | 5.681 | 5.730 | 5.584 | 5.501 | 0.891 | 1.02× | 6.92× | 3/3 |
| 512 → 16 | 3.026 | 2.983 | 2.912 | 2.878 | 3.253 | 2.896 | 0.180 | 1.01× | 16.82× | 3/3 |
| 512 → 128 | 8.423 | 8.085 | 7.754 | 7.771 | 7.728 | 7.655 | 0.925 | 1.04× | 9.11× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-exact trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 16 | 242.6 | 242.6 | 49.2 | 57.8 | 19.90 | 0.997 | 0.917–1.221 | — |
| cpu-exact | 32 → 16 | 248.8 | 248.8 | 43.5 | 53.4 | 22.23 | 0.919 | 0.910–1.204 | 3/3 |
| cpu-screen3 | 32 → 16 | 250.8 | 250.8 | 42.6 | 50.7 | 22.80 | 0.906 | 0.883–1.170 | 3/3 |
| cpu-subspace | 32 → 16 | 246.8 | 246.8 | 41.9 | 43.6 | 23.78 | 0.877 | 0.868–1.169 | 3/3 |
| cpu-pack-screen3 | 32 → 16 | 240.1 | 240.1 | 41.7 | 49.4 | 23.28 | 0.885 | 0.852–1.233 | 3/3 |
| cpu-pack-subspace | 32 → 16 | 274.3 | 274.3 | 41.5 | 45.9 | 23.76 | 0.887 | 0.870–1.156 | 3/3 |
| cuda | 32 → 16 | 42.5 | 42.5 | 6.7 | 23.6 | 127.29 | 0.162 | 0.149–0.232 | 3/3 |
| cpu | 32 → 128 | 233.1 | 233.1 | 45.4 | 53.4 | 21.39 | 6.171 | 6.158–6.677 | — |
| cpu-exact | 32 → 128 | 277.2 | 277.2 | 43.7 | 49.0 | 22.22 | 6.035 | 5.873–6.221 | 3/3 |
| cpu-screen3 | 32 → 128 | 238.1 | 238.1 | 42.2 | 47.8 | 23.33 | 5.681 | 5.679–5.953 | 3/3 |
| cpu-subspace | 32 → 128 | 230.6 | 230.6 | 41.9 | 48.6 | 23.29 | 5.730 | 5.634–5.984 | 3/3 |
| cpu-pack-screen3 | 32 → 128 | 251.4 | 251.4 | 40.6 | 47.7 | 23.82 | 5.584 | 5.494–5.823 | 3/3 |
| cpu-pack-subspace | 32 → 128 | 245.5 | 245.5 | 40.7 | 46.3 | 24.13 | 5.501 | 5.491–5.877 | 3/3 |
| cuda | 32 → 128 | 29.1 | 29.1 | 6.7 | 6.8 | 147.91 | 0.891 | 0.881–0.903 | 0/3 |
| cpu | 512 → 16 | 2259.5 | 2259.5 | 47.1 | 54.6 | 20.69 | 3.026 | 2.985–3.357 | — |
| cpu-exact | 512 → 16 | 2246.7 | 2246.7 | 44.9 | 98.6 | 19.94 | 2.983 | 2.952–3.319 | 3/3 |
| cpu-screen3 | 512 → 16 | 2223.9 | 2223.9 | 43.2 | 47.8 | 22.87 | 2.912 | 2.880–3.235 | 3/3 |
| cpu-subspace | 512 → 16 | 2219.7 | 2219.7 | 43.0 | 50.1 | 22.79 | 2.878 | 2.873–3.255 | 3/3 |
| cpu-pack-screen3 | 512 → 16 | 2591.2 | 2591.2 | 42.3 | 48.8 | 22.92 | 3.253 | 2.880–3.423 | 3/3 |
| cpu-pack-subspace | 512 → 16 | 2228.0 | 2228.0 | 41.7 | 51.2 | 22.68 | 2.896 | 2.871–3.212 | 3/3 |
| cuda | 512 → 16 | 71.6 | 71.6 | 6.9 | 13.8 | 137.07 | 0.180 | 0.173–0.184 | 3/3 |
| cpu | 512 → 128 | 2282.4 | 2282.4 | 46.7 | 52.3 | 20.82 | 8.423 | 8.173–8.597 | — |
| cpu-exact | 512 → 128 | 2263.3 | 2263.3 | 44.9 | 52.0 | 21.69 | 8.085 | 8.067–8.173 | 3/3 |
| cpu-screen3 | 512 → 128 | 2209.1 | 2209.1 | 42.7 | 49.2 | 22.90 | 7.754 | 7.675–7.821 | 3/3 |
| cpu-subspace | 512 → 128 | 2195.8 | 2195.8 | 42.9 | 49.7 | 22.81 | 7.771 | 7.679–7.814 | 3/3 |
| cpu-pack-screen3 | 512 → 128 | 2218.4 | 2218.4 | 41.8 | 47.4 | 23.36 | 7.728 | 7.644–7.733 | 3/3 |
| cpu-pack-subspace | 512 → 128 | 2206.3 | 2206.3 | 41.8 | 48.4 | 23.36 | 7.655 | 7.619–7.693 | 3/3 |
| cuda | 512 → 128 | 62.2 | 62.2 | 6.7 | 7.0 | 147.24 | 0.925 | 0.925–0.931 | 0/3 |
