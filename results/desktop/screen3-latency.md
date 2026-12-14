# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Screen and fast-screen use four bits. Screen3 uses three. Each estimates which rows qualify for scoring with the original weights. See the [same-input bound checks](screen.md). Its one-time preparation and disk space are separate from request times.

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.330 | 1.759 | 4.302 | 4.430 | Paris |
| cpu-screen | 0.361 | 2.225 | 4.584 | 4.724 | Paris |
| cpu-screen3 | 0.344 | 1.913 | 4.272 | 4.389 | Paris |

| Tokens in → out | cpu end s | cpu-screen end s | cpu-screen3 end s | cpu / cpu-screen | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 16 | 1.243 | 1.204 | 1.190 | 1.03× | 5/5 |
| 32 → 128 | 7.161 | 6.920 | 6.815 | 1.03× | 5/5 |
| 512 → 16 | 4.387 | 4.261 | 4.227 | 1.03× | 5/5 |
| 512 → 128 | 10.541 | 10.343 | 10.130 | 1.02× | 5/5 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-screen trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 16 | 451.1 | 451.1 | 51.2 | 56.2 | 19.04 | 1.243 | 1.194–1.419 | — |
| cpu-screen | 32 → 16 | 431.9 | 431.9 | 49.8 | 55.9 | 19.43 | 1.204 | 1.163–1.386 | 5/5 |
| cpu-screen3 | 32 → 16 | 430.1 | 430.1 | 48.7 | 60.4 | 19.68 | 1.190 | 1.162–1.381 | 5/5 |
| cpu | 32 → 128 | 420.6 | 420.6 | 51.5 | 60.7 | 18.88 | 7.161 | 7.029–7.249 | — |
| cpu-screen | 32 → 128 | 440.7 | 440.7 | 50.0 | 57.4 | 19.59 | 6.920 | 6.863–7.151 | 5/5 |
| cpu-screen3 | 32 → 128 | 444.2 | 444.2 | 49.3 | 56.2 | 19.99 | 6.815 | 6.736–6.904 | 5/5 |
| cpu | 512 → 16 | 3546.6 | 3546.6 | 54.3 | 62.6 | 17.85 | 4.387 | 4.246–4.430 | — |
| cpu-screen | 512 → 16 | 3440.7 | 3440.7 | 54.5 | 65.3 | 17.93 | 4.261 | 4.236–4.396 | 5/5 |
| cpu-screen3 | 512 → 16 | 3435.0 | 3435.0 | 52.0 | 61.5 | 18.71 | 4.227 | 4.171–4.404 | 5/5 |
| cpu | 512 → 128 | 3397.1 | 3397.1 | 54.5 | 63.4 | 17.95 | 10.541 | 10.405–10.588 | — |
| cpu-screen | 512 → 128 | 3426.8 | 3426.8 | 52.9 | 60.6 | 18.54 | 10.343 | 10.189–10.660 | 5/5 |
| cpu-screen3 | 512 → 128 | 3374.7 | 3374.7 | 52.1 | 59.6 | 18.80 | 10.130 | 10.079–10.232 | 5/5 |

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.713 | 1.294 | 1.294 | 1.350 | Paris |
| cpu-screen | 0.700 | 1.297 | 1.297 | 1.410 | Paris |
| cpu-screen3 | 0.793 | 1.397 | 1.397 | 1.458 | Paris |

| Tokens in → out | cpu end s | cpu-screen end s | cpu-screen3 end s | cpu / cpu-screen | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 16 | 0.944 | 0.919 | 0.922 | 1.03× | 5/5 |
| 32 → 128 | 6.142 | 5.746 | 5.785 | 1.07× | 5/5 |
| 512 → 16 | 3.006 | 2.977 | 2.872 | 1.01× | 5/5 |
| 512 → 128 | 8.275 | 7.930 | 7.833 | 1.04× | 5/5 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-screen trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 16 | 252.2 | 252.2 | 44.8 | 56.6 | 21.68 | 0.944 | 0.906–1.237 | — |
| cpu-screen | 32 → 16 | 272.3 | 272.3 | 42.3 | 50.0 | 23.22 | 0.919 | 0.883–1.175 | 5/5 |
| cpu-screen3 | 32 → 16 | 258.3 | 258.3 | 42.9 | 48.7 | 22.83 | 0.922 | 0.895–1.172 | 5/5 |
| cpu | 32 → 128 | 250.6 | 250.6 | 45.1 | 51.6 | 21.55 | 6.142 | 6.079–6.367 | — |
| cpu-screen | 32 → 128 | 229.9 | 229.9 | 42.5 | 48.1 | 23.08 | 5.746 | 5.688–6.086 | 5/5 |
| cpu-screen3 | 32 → 128 | 243.2 | 243.2 | 42.3 | 50.0 | 23.05 | 5.785 | 5.715–5.996 | 5/5 |
| cpu | 512 → 16 | 2304.1 | 2304.1 | 46.0 | 54.9 | 21.24 | 3.006 | 2.931–3.379 | — |
| cpu-screen | 512 → 16 | 2247.1 | 2247.1 | 43.9 | 51.1 | 22.51 | 2.977 | 2.880–3.238 | 5/5 |
| cpu-screen3 | 512 → 16 | 2214.5 | 2214.5 | 43.6 | 48.8 | 22.54 | 2.872 | 2.841–3.467 | 5/5 |
| cpu | 512 → 128 | 2263.5 | 2263.5 | 46.1 | 52.7 | 21.31 | 8.275 | 8.169–8.384 | — |
| cpu-screen | 512 → 128 | 2212.4 | 2212.4 | 43.4 | 51.1 | 22.20 | 7.930 | 7.774–8.138 | 5/5 |
| cpu-screen3 | 512 → 128 | 2275.6 | 2275.6 | 42.8 | 49.1 | 22.62 | 7.833 | 7.715–8.019 | 5/5 |
