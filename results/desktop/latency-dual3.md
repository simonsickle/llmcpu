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
| cpu | 0.338 | 1.808 | 4.248 | 4.360 | Paris |
| cpu-screen | 0.383 | 1.882 | 4.237 | 4.371 | Paris |
| cpu-screen3 | 0.333 | 2.353 | 4.804 | 4.916 | Paris |

| Tokens in → out | cpu end s | cpu-screen end s | cpu-screen3 end s | cpu / cpu-screen | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 16 | 1.202 | 1.172 | 1.187 | 1.02× | 5/5 |
| 32 → 128 | 7.093 | 6.857 | 6.850 | 1.03× | 5/5 |
| 512 → 16 | 4.243 | 4.182 | 4.400 | 1.01× | 5/5 |
| 512 → 128 | 10.518 | 10.179 | 10.280 | 1.03× | 5/5 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-screen trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 16 | 426.2 | 426.2 | 51.0 | 59.0 | 19.02 | 1.202 | 1.188–1.547 | — |
| cpu-screen | 32 → 16 | 421.9 | 421.9 | 48.9 | 57.6 | 19.89 | 1.172 | 1.161–1.373 | 5/5 |
| cpu-screen3 | 32 → 16 | 422.1 | 422.1 | 49.6 | 61.2 | 19.70 | 1.187 | 1.178–1.431 | 5/5 |
| cpu | 32 → 128 | 430.7 | 430.7 | 51.3 | 58.0 | 19.12 | 7.093 | 7.065–7.189 | — |
| cpu-screen | 32 → 128 | 418.7 | 418.7 | 49.6 | 55.9 | 19.72 | 6.857 | 6.791–6.889 | 5/5 |
| cpu-screen3 | 32 → 128 | 435.1 | 435.1 | 49.4 | 57.8 | 19.76 | 6.850 | 6.820–6.994 | 5/5 |
| cpu | 512 → 16 | 3400.3 | 3400.3 | 54.1 | 64.1 | 17.81 | 4.243 | 4.172–4.414 | — |
| cpu-screen | 512 → 16 | 3383.0 | 3383.0 | 52.6 | 61.2 | 18.62 | 4.182 | 4.163–4.335 | 5/5 |
| cpu-screen3 | 512 → 16 | 3552.1 | 3552.1 | 52.4 | 64.9 | 18.34 | 4.400 | 4.337–4.780 | 5/5 |
| cpu | 512 → 128 | 3434.5 | 3434.5 | 54.2 | 61.3 | 17.99 | 10.518 | 10.405–10.687 | — |
| cpu-screen | 512 → 128 | 3372.3 | 3372.3 | 52.6 | 59.8 | 18.71 | 10.179 | 10.152–10.219 | 5/5 |
| cpu-screen3 | 512 → 128 | 3445.1 | 3445.1 | 52.4 | 60.8 | 18.58 | 10.280 | 10.193–10.415 | 5/5 |

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.639 | 1.203 | 1.203 | 1.263 | Paris |
| cpu-screen | 0.894 | 1.501 | 1.501 | 1.557 | Paris |
| cpu-screen3 | 0.671 | 1.304 | 1.304 | 1.359 | Paris |

| Tokens in → out | cpu end s | cpu-screen end s | cpu-screen3 end s | cpu / cpu-screen | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 16 | 0.980 | 0.894 | 0.877 | 1.10× | 5/5 |
| 32 → 128 | 6.166 | 5.653 | 5.753 | 1.09× | 5/5 |
| 512 → 16 | 3.066 | 2.873 | 2.883 | 1.07× | 5/5 |
| 512 → 128 | 8.281 | 7.806 | 7.934 | 1.06× | 5/5 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-screen trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 16 | 261.6 | 261.6 | 46.5 | 59.9 | 20.41 | 0.980 | 0.925–1.228 | — |
| cpu-screen | 32 → 16 | 234.8 | 234.8 | 42.1 | 44.3 | 23.58 | 0.894 | 0.865–1.179 | 5/5 |
| cpu-screen3 | 32 → 16 | 240.2 | 240.2 | 42.0 | 50.6 | 23.63 | 0.877 | 0.870–1.200 | 5/5 |
| cpu | 32 → 128 | 259.2 | 259.2 | 45.1 | 54.0 | 21.53 | 6.166 | 6.047–6.444 | — |
| cpu-screen | 32 → 128 | 231.1 | 231.1 | 42.1 | 46.4 | 23.43 | 5.653 | 5.641–6.017 | 5/5 |
| cpu-screen3 | 32 → 128 | 237.2 | 237.2 | 42.0 | 50.8 | 23.03 | 5.753 | 5.664–6.022 | 5/5 |
| cpu | 512 → 16 | 2367.6 | 2367.6 | 46.0 | 51.9 | 21.45 | 3.066 | 2.929–3.357 | — |
| cpu-screen | 512 → 16 | 2218.9 | 2218.9 | 43.0 | 49.9 | 22.91 | 2.873 | 2.856–3.445 | 5/5 |
| cpu-screen3 | 512 → 16 | 2225.3 | 2225.3 | 43.0 | 53.0 | 22.17 | 2.883 | 2.845–3.530 | 5/5 |
| cpu | 512 → 128 | 2227.4 | 2227.4 | 46.1 | 53.0 | 21.01 | 8.281 | 8.174–8.347 | — |
| cpu-screen | 512 → 128 | 2229.1 | 2229.1 | 43.2 | 49.2 | 22.79 | 7.806 | 7.766–7.997 | 5/5 |
| cpu-screen3 | 512 → 128 | 2210.1 | 2210.1 | 43.3 | 51.8 | 22.39 | 7.934 | 7.785–8.205 | 5/5 |
