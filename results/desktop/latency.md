# Local inference latency

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Stock-tuned uses the original CPU kernels and normal in-memory loader with the same generation and prompt worker pools as the optimized CPU. Stock uses the generation workers for both stages. CPU uses the local optimized kernels and prepared weight layout when available. CUDA uses the NVIDIA build.

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| stock-tuned | 7.680 | 8.765 | 11.596 | 11.727 | Paris |
| cpu | 0.338 | 1.872 | 4.317 | 4.440 | Paris |
| cuda | 5.578 | 5.729 | 5.965 | 5.981 | Paris |
| stock | 7.791 | 8.924 | 11.626 | 11.756 | Paris |

| Tokens in → out | stock-tuned end s | cpu end s | cuda end s | stock end s | stock-tuned / cpu | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 1.582 | 1.255 | 0.189 | 1.557 | 1.26× | 6.63× | 3/3 |
| 32 → 256 | 17.065 | 14.318 | 2.061 | 17.222 | 1.19× | 6.95× | 3/3 |
| 1024 → 16 | 15.218 | 8.234 | 0.340 | 16.828 | 1.85× | 24.24× | 3/3 |
| 1024 → 256 | 32.161 | 22.459 | 2.249 | 33.389 | 1.43× | 9.98× | 3/3 |
| 92 copy → 48 | 4.532 | 3.433 | 0.453 | 4.477 | 1.32× | 7.57× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired stock-tuned and cpu trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock-tuned | 32 → 16 | 643.7 | 643.7 | 62.1 | 68.4 | 15.66 | 1.582 | 1.578–1.645 | 3/3 |
| cpu | 32 → 16 | 455.8 | 455.8 | 52.1 | 57.0 | 18.89 | 1.255 | 1.218–1.401 | — |
| cuda | 32 → 16 | 51.9 | 51.9 | 7.7 | 28.1 | 109.41 | 0.189 | 0.189–0.194 | 0/3 |
| stock | 32 → 16 | 601.8 | 601.8 | 62.5 | 66.9 | 15.85 | 1.557 | 1.519–1.647 | 3/3 |
| stock-tuned | 32 → 256 | 597.9 | 597.9 | 63.5 | 71.7 | 15.49 | 17.065 | 16.989–17.206 | 3/3 |
| cpu | 32 → 256 | 431.8 | 431.8 | 52.4 | 60.3 | 18.41 | 14.318 | 14.034–14.361 | — |
| cuda | 32 → 256 | 55.1 | 55.1 | 7.7 | 8.0 | 127.13 | 2.061 | 2.056–2.065 | 0/3 |
| stock | 32 → 256 | 587.1 | 587.1 | 63.2 | 72.2 | 15.32 | 17.222 | 17.061–17.281 | 3/3 |
| stock-tuned | 1024 → 16 | 14124.6 | 14124.6 | 69.1 | 77.3 | 14.14 | 15.218 | 15.182–15.593 | 3/3 |
| cpu | 1024 → 16 | 7338.5 | 7338.5 | 57.0 | 64.2 | 17.20 | 8.234 | 8.077–8.803 | — |
| cuda | 1024 → 16 | 208.6 | 208.6 | 7.9 | 19.5 | 114.03 | 0.340 | 0.336–0.356 | 0/3 |
| stock | 1024 → 16 | 15701.7 | 15701.7 | 69.7 | 109.3 | 14.08 | 16.828 | 16.713–16.931 | 3/3 |
| stock-tuned | 1024 → 256 | 14354.3 | 14354.3 | 68.6 | 76.1 | 14.32 | 32.161 | 32.147–32.295 | 3/3 |
| cpu | 1024 → 256 | 7529.4 | 7529.4 | 57.4 | 65.1 | 17.08 | 22.459 | 22.083–22.889 | — |
| cuda | 1024 → 256 | 205.5 | 205.5 | 7.9 | 8.1 | 124.78 | 2.249 | 2.248–2.250 | 0/3 |
| stock | 1024 → 256 | 15551.1 | 15551.1 | 68.1 | 76.8 | 14.29 | 33.389 | 33.233–33.947 | 3/3 |
| stock-tuned | 92 copy → 48 | 1531.9 | 1531.9 | 62.8 | 69.2 | 15.71 | 4.532 | 4.506–4.547 | 3/3 |
| cpu | 92 copy → 48 | 940.8 | 940.8 | 51.6 | 61.8 | 18.86 | 3.433 | 3.420–3.457 | — |
| cuda | 92 copy → 48 | 70.2 | 70.2 | 7.7 | 7.9 | 123.72 | 0.453 | 0.450–0.462 | 3/3 |
| stock | 92 copy → 48 | 1473.3 | 1473.3 | 62.2 | 69.6 | 15.81 | 4.477 | 4.442–4.563 | 3/3 |

### Distance to 1,000× CUDA speed

TTFT ratio divides CPU latency by CUDA latency. Decode ratio divides CUDA tokens/s by CPU tokens/s. A ratio above one means CUDA is faster. The time budget is CUDA end time divided by the target factor. The last column divides CPU end time by that budget.

| In → out | TTFT ratio | Decode ratio | CPU end ms | CUDA end ms | Budget ms | CPU speedup still needed |
|---|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 8.79× | 5.79× | 1254.7 | 189.4 | 0.1894 | 6,625.2× |
| 32 → 256 | 7.84× | 6.91× | 14318.0 | 2061.0 | 2.0610 | 6,947.0× |
| 1024 → 16 | 35.18× | 6.63× | 8234.3 | 339.8 | 0.3398 | 24,236.1× |
| 1024 → 256 | 36.64× | 7.31× | 22458.7 | 2249.3 | 2.2493 | 9,984.9× |
| 92 copy → 48 | 13.41× | 6.56× | 3433.1 | 453.2 | 0.4532 | 7,574.7× |

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| stock-tuned | 15.013 | 15.418 | 15.418 | 15.469 | Paris |
| cpu | 0.735 | 1.681 | 1.681 | 1.753 | Paris |
| cuda | 8.400 | 8.562 | 8.562 | 8.578 | Paris |
| stock | 22.713 | 23.132 | 23.132 | 23.183 | Paris |

| Tokens in → out | stock-tuned end s | cpu end s | cuda end s | stock end s | stock-tuned / cpu | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 1.127 | 0.949 | 0.138 | 1.125 | 1.19× | 6.86× | 3/3 |
| 32 → 256 | 13.313 | 12.043 | 1.780 | 13.386 | 1.11× | 6.77× | 3/3 |
| 1024 → 16 | 12.632 | 5.569 | 0.232 | 10.693 | 2.27× | 23.98× | 3/3 |
| 1024 → 256 | 25.285 | 17.312 | 1.859 | 23.237 | 1.46× | 9.31× | 3/3 |
| 88 copy → 48 | 3.264 | 2.738 | 0.363 | 3.256 | 1.19× | 7.53× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired stock-tuned and cpu trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock-tuned | 32 → 16 | 369.7 | 369.7 | 49.4 | 56.6 | 20.00 | 1.127 | 1.115–1.225 | 3/3 |
| cpu | 32 → 16 | 262.8 | 262.8 | 45.2 | 54.0 | 21.55 | 0.949 | 0.947–1.319 | — |
| cuda | 32 → 16 | 27.4 | 27.4 | 6.6 | 15.5 | 136.52 | 0.138 | 0.136–0.144 | 3/3 |
| stock | 32 → 16 | 380.0 | 380.0 | 49.1 | 54.4 | 20.13 | 1.125 | 1.114–1.126 | 3/3 |
| stock-tuned | 32 → 256 | 367.5 | 367.5 | 49.7 | 56.1 | 19.74 | 13.313 | 13.207–13.414 | 3/3 |
| cpu | 32 → 256 | 257.4 | 257.4 | 45.3 | 51.3 | 21.64 | 12.043 | 12.002–12.897 | — |
| cuda | 32 → 256 | 30.4 | 30.4 | 6.7 | 6.9 | 145.78 | 1.780 | 1.765–1.794 | 0/3 |
| stock | 32 → 256 | 374.0 | 374.0 | 49.5 | 56.3 | 19.70 | 13.386 | 13.154–13.417 | 3/3 |
| stock-tuned | 1024 → 16 | 11840.5 | 11840.5 | 51.5 | 58.4 | 19.07 | 12.632 | 12.590–12.735 | 3/3 |
| cpu | 1024 → 16 | 4849.9 | 4849.9 | 47.7 | 51.2 | 20.74 | 5.569 | 5.501–6.176 | — |
| cuda | 1024 → 16 | 121.7 | 121.7 | 6.8 | 14.1 | 135.98 | 0.232 | 0.224–0.260 | 3/3 |
| stock | 1024 → 16 | 9915.2 | 9915.2 | 51.2 | 58.4 | 19.29 | 10.693 | 10.594–10.737 | 3/3 |
| stock-tuned | 1024 → 256 | 11787.9 | 11787.9 | 52.1 | 57.7 | 18.93 | 25.285 | 25.211–25.292 | 3/3 |
| cpu | 1024 → 256 | 4844.1 | 4844.1 | 47.6 | 54.6 | 20.45 | 17.312 | 17.164–17.545 | — |
| cuda | 1024 → 256 | 112.0 | 112.0 | 6.8 | 7.0 | 146.41 | 1.859 | 1.854–1.882 | 0/3 |
| stock | 1024 → 256 | 9815.4 | 9815.4 | 51.7 | 58.6 | 18.94 | 23.237 | 23.211–23.276 | 3/3 |
| stock-tuned | 88 copy → 48 | 885.1 | 885.1 | 49.6 | 54.8 | 19.76 | 3.264 | 3.245–3.358 | 3/3 |
| cpu | 88 copy → 48 | 524.9 | 524.9 | 45.5 | 51.0 | 21.63 | 2.738 | 2.682–2.791 | — |
| cuda | 88 copy → 48 | 34.7 | 34.7 | 6.7 | 6.9 | 143.02 | 0.363 | 0.357–0.379 | 3/3 |
| stock | 88 copy → 48 | 883.6 | 883.6 | 49.3 | 56.0 | 19.81 | 3.256 | 3.238–3.264 | 3/3 |

### Distance to 1,000× CUDA speed

TTFT ratio divides CPU latency by CUDA latency. Decode ratio divides CUDA tokens/s by CPU tokens/s. A ratio above one means CUDA is faster. The time budget is CUDA end time divided by the target factor. The last column divides CPU end time by that budget.

| In → out | TTFT ratio | Decode ratio | CPU end ms | CUDA end ms | Budget ms | CPU speedup still needed |
|---|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 9.60× | 6.34× | 948.5 | 138.2 | 0.1382 | 6,860.9× |
| 32 → 256 | 8.47× | 6.74× | 12042.6 | 1780.0 | 1.7800 | 6,765.4× |
| 1024 → 16 | 39.86× | 6.56× | 5568.9 | 232.2 | 0.2322 | 23,980.8× |
| 1024 → 256 | 43.24× | 7.16× | 17312.1 | 1859.4 | 1.8594 | 9,310.8× |
| 88 copy → 48 | 15.14× | 6.61× | 2737.9 | 363.4 | 0.3634 | 7,533.7× |

## qwen38

GGUF `Qwen3.8-27B-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| stock-tuned | 11.981 | 12.984 | 12.984 | 13.216 | Paris |
| cpu | 0.319 | 2.098 | 2.098 | 2.297 | Paris |
| cuda | 8.620 | 8.677 | 8.677 | 8.703 | Paris |
| stock | 9.386 | 10.822 | 10.822 | 11.087 | Paris |

| Tokens in → out | stock-tuned end s | cpu end s | cuda end s | stock end s | stock-tuned / cpu | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 4.541 | 3.983 | 0.330 | 5.483 | 1.14× | 12.09× | 3/3 |
| 32 → 256 | 60.247 | 53.038 | 4.983 | 60.494 | 1.14× | 10.64× | 3/3 |
| 1024 → 16 | 33.715 | 21.711 | 0.581 | 42.279 | 1.55× | 37.35× | 3/3 |
| 1024 → 256 | 90.858 | 72.278 | 5.252 | 98.851 | 1.26× | 13.76× | 3/3 |
| 88 copy → 48 | 13.806 | 11.838 | 0.963 | 14.654 | 1.17× | 12.29× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired stock-tuned and cpu trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| stock-tuned | 32 → 16 | 1081.4 | 1081.4 | 228.9 | 242.5 | 4.34 | 4.541 | 4.538–5.053 | 3/3 |
| cpu | 32 → 16 | 886.1 | 886.1 | 205.9 | 235.9 | 4.76 | 3.983 | 3.908–4.879 | — |
| cuda | 32 → 16 | 35.3 | 35.3 | 19.3 | 23.1 | 50.98 | 0.330 | 0.330–0.335 | 3/3 |
| stock | 32 → 16 | 1551.6 | 1551.6 | 261.4 | 276.1 | 3.82 | 5.483 | 4.970–5.533 | 3/3 |
| stock-tuned | 32 → 256 | 1078.1 | 1078.1 | 230.4 | 244.9 | 4.31 | 60.247 | 60.165–60.406 | 3/3 |
| cpu | 32 → 256 | 727.8 | 727.8 | 203.0 | 219.9 | 4.87 | 53.038 | 52.656–54.619 | — |
| cuda | 32 → 256 | 35.3 | 35.3 | 19.3 | 19.6 | 51.57 | 4.983 | 4.979–4.983 | 0/3 |
| stock | 32 → 256 | 1322.6 | 1322.6 | 230.3 | 244.6 | 4.31 | 60.494 | 60.416–60.602 | 3/3 |
| stock-tuned | 1024 → 16 | 30167.3 | 30167.3 | 235.3 | 248.8 | 4.23 | 33.715 | 33.227–34.226 | 3/3 |
| cpu | 1024 → 16 | 18581.1 | 18581.1 | 206.3 | 221.4 | 4.81 | 21.711 | 20.994–21.880 | — |
| cuda | 1024 → 16 | 284.9 | 284.9 | 19.4 | 22.9 | 50.75 | 0.581 | 0.577–0.587 | 0/3 |
| stock | 1024 → 16 | 38761.2 | 38761.2 | 233.3 | 248.5 | 4.26 | 42.279 | 42.198–42.370 | 3/3 |
| stock-tuned | 1024 → 256 | 30504.3 | 30504.3 | 235.0 | 249.9 | 4.23 | 90.858 | 90.319–90.983 | 3/3 |
| cpu | 1024 → 256 | 18880.8 | 18880.8 | 207.4 | 221.4 | 4.78 | 72.278 | 71.441–72.827 | — |
| cuda | 1024 → 256 | 282.2 | 282.2 | 19.4 | 19.7 | 51.31 | 5.252 | 5.248–5.253 | 0/3 |
| stock | 1024 → 256 | 38677.3 | 38677.3 | 234.2 | 249.2 | 4.24 | 98.851 | 98.789–99.225 | 3/3 |
| stock-tuned | 88 copy → 48 | 2915.4 | 2915.4 | 230.3 | 245.0 | 4.31 | 13.806 | 13.740–13.992 | 3/3 |
| cpu | 88 copy → 48 | 2249.4 | 2249.4 | 203.0 | 217.5 | 4.90 | 11.838 | 11.332–12.404 | — |
| cuda | 88 copy → 48 | 46.9 | 46.9 | 19.4 | 19.7 | 51.35 | 0.963 | 0.961–0.982 | 3/3 |
| stock | 88 copy → 48 | 3567.9 | 3567.9 | 234.0 | 249.8 | 4.24 | 14.654 | 14.567–14.827 | 3/3 |

### Distance to 1,000× CUDA speed

TTFT ratio divides CPU latency by CUDA latency. Decode ratio divides CUDA tokens/s by CPU tokens/s. A ratio above one means CUDA is faster. The time budget is CUDA end time divided by the target factor. The last column divides CPU end time by that budget.

| In → out | TTFT ratio | Decode ratio | CPU end ms | CUDA end ms | Budget ms | CPU speedup still needed |
|---|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 25.10× | 10.72× | 3983.5 | 329.6 | 0.3296 | 12,086.0× |
| 32 → 256 | 20.65× | 10.58× | 53037.8 | 4983.2 | 4.9832 | 10,643.4× |
| 1024 → 16 | 65.22× | 10.56× | 21710.8 | 581.2 | 0.5812 | 37,353.0× |
| 1024 → 256 | 66.91× | 10.74× | 72278.3 | 5251.9 | 5.2519 | 13,762.2× |
| 88 copy → 48 | 48.00× | 10.48× | 11838.3 | 962.9 | 0.9629 | 12,294.5× |
