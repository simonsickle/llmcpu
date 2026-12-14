# Host computation and expert transfers

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

The CUDA modes use the same NVIDIA binary. Plain CUDA uses its normal full offload. The host mode keeps all routed experts in RAM and computes them on the CPU. Upload, mixed and compute use a limited expert cache in VRAM. When full, they respectively assign 0%, 50% and 100% of cache misses to host computation. They illustrate constrained VRAM, even though each model fits the card individually. The loader reports model buffers and the separate expert cache. These numbers exclude context, temporary buffers and other applications. The CPU share is a configuration parameter. No hardware counter or cache hit rate is inferred from it.

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Engine | CUDA model MiB | Requested expert cache MiB | Allocated MiB | CPU share of misses |
|---|---:|---:|---:|---:|
| cuda | 16408.58 | — | — | — |
| cuda-host | 856.57 | — | — | — |
| cuda-upload | 856.57 | 2048 | 2043.35 | 0% |
| cuda-mixed | 856.57 | 2048 | 2043.35 | 50% |
| cuda-compute | 856.57 | 2048 | 2043.35 | 100% |

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.365 | 1.818 | 4.251 | 4.362 | Paris |
| cuda | 6.585 | 6.706 | 6.939 | 6.954 | Paris |
| cuda-host | 2.144 | 3.673 | 5.024 | 5.111 | Paris |
| cuda-upload | 3.449 | 4.355 | 6.163 | 6.302 | Paris |
| cuda-mixed | 3.500 | 4.095 | 5.633 | 5.716 | Paris |
| cuda-compute | 3.335 | 3.779 | 5.005 | 5.064 | Paris |

| Tokens in → out | cpu end s | cuda end s | cuda-host end s | cuda-upload end s | cuda-mixed end s | cuda-compute end s | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 1 | 0.434 | 0.036 | 1.134 | 0.731 | 0.717 | 0.711 | 12.23× | 3/3 |
| 32 → 64 | 3.736 | 0.562 | 3.298 | 4.813 | 3.251 | 2.447 | 6.65× | 0/3 |
| 512 → 1 | 3.673 | 0.096 | 1.776 | 1.204 | 1.215 | 1.199 | 38.13× | 3/3 |
| 512 → 64 | 7.377 | 0.628 | 3.905 | 5.109 | 3.675 | 2.861 | 11.74× | 0/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cuda trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 1 | 434.0 | 434.0 | — | — | — | 0.434 | 0.425–0.586 | — |
| cuda | 32 → 1 | 35.3 | 35.3 | — | — | — | 0.036 | 0.033–0.056 | 3/3 |
| cuda-host | 32 → 1 | 1134.2 | 1134.2 | — | — | — | 1.134 | 1.125–1.447 | 3/3 |
| cuda-upload | 32 → 1 | 731.0 | 731.0 | — | — | — | 0.731 | 0.725–0.743 | 3/3 |
| cuda-mixed | 32 → 1 | 717.2 | 717.2 | — | — | — | 0.717 | 0.710–0.733 | 3/3 |
| cuda-compute | 32 → 1 | 711.3 | 711.3 | — | — | — | 0.711 | 0.711–0.770 | 3/3 |
| cpu | 32 → 64 | 442.6 | 442.6 | 51.3 | 56.9 | 19.13 | 3.736 | 3.712–3.791 | — |
| cuda | 32 → 64 | 64.4 | 64.4 | 7.7 | 8.0 | 126.24 | 0.562 | 0.532–0.570 | 0/3 |
| cuda-host | 32 → 64 | 1083.1 | 1083.1 | 35.4 | 38.6 | 28.05 | 3.298 | 3.265–3.475 | 0/3 |
| cuda-upload | 32 → 64 | 733.6 | 733.6 | 63.6 | 79.7 | 15.42 | 4.813 | 4.764–4.973 | 0/3 |
| cuda-mixed | 32 → 64 | 720.7 | 720.7 | 39.5 | 47.8 | 24.89 | 3.251 | 3.244–3.286 | 0/3 |
| cuda-compute | 32 → 64 | 723.9 | 723.9 | 26.6 | 29.9 | 36.96 | 2.447 | 2.377–2.644 | 0/3 |
| cpu | 512 → 1 | 3672.7 | 3672.7 | — | — | — | 3.673 | 3.661–3.859 | — |
| cuda | 512 → 1 | 96.1 | 96.1 | — | — | — | 0.096 | 0.094–0.115 | 3/3 |
| cuda-host | 512 → 1 | 1776.2 | 1776.2 | — | — | — | 1.776 | 1.763–2.043 | 3/3 |
| cuda-upload | 512 → 1 | 1203.5 | 1203.5 | — | — | — | 1.204 | 1.198–1.218 | 3/3 |
| cuda-mixed | 512 → 1 | 1214.8 | 1214.8 | — | — | — | 1.215 | 1.196–1.226 | 3/3 |
| cuda-compute | 512 → 1 | 1198.3 | 1198.3 | — | — | — | 1.199 | 1.184–1.200 | 3/3 |
| cpu | 512 → 64 | 3830.3 | 3830.3 | 54.5 | 61.8 | 17.96 | 7.377 | 7.200–7.631 | — |
| cuda | 512 → 64 | 123.7 | 123.7 | 7.8 | 8.0 | 122.04 | 0.628 | 0.609–0.641 | 0/3 |
| cuda-host | 512 → 64 | 1666.3 | 1666.3 | 35.4 | 37.3 | 28.15 | 3.905 | 3.827–3.985 | 0/3 |
| cuda-upload | 512 → 64 | 1202.8 | 1202.8 | 60.3 | 79.9 | 16.13 | 5.109 | 5.090–5.146 | 0/3 |
| cuda-mixed | 512 → 64 | 1211.1 | 1211.1 | 37.8 | 48.3 | 25.62 | 3.675 | 3.649–3.682 | 0/3 |
| cuda-compute | 512 → 64 | 1188.0 | 1188.0 | 26.0 | 30.1 | 37.66 | 2.861 | 2.844–2.874 | 0/3 |

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Engine | CUDA model MiB | Requested expert cache MiB | Allocated MiB | CPU share of misses |
|---|---:|---:|---:|---:|
| cuda | 19861.46 | — | — | — |
| cuda-host | 2581.46 | — | — | — |
| cuda-upload | 2581.46 | 2048 | 2046.94 | 0% |
| cuda-mixed | 2581.46 | 2048 | 2046.94 | 50% |
| cuda-compute | 2581.46 | 2048 | 2046.94 | 100% |

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.682 | 1.279 | 1.279 | 1.334 | Paris |
| cuda | 16.203 | 16.556 | 16.556 | 16.628 | Paris |
| cuda-host | 2.561 | 3.879 | 3.879 | 3.916 | Paris |
| cuda-upload | 4.197 | 4.605 | 4.605 | 4.650 | Paris |
| cuda-mixed | 4.242 | 4.642 | 4.642 | 4.687 | Paris |
| cuda-compute | 4.090 | 4.487 | 4.487 | 4.532 | Paris |

| Tokens in → out | cpu end s | cuda end s | cuda-host end s | cuda-upload end s | cuda-mixed end s | cuda-compute end s | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 1 | 0.267 | 0.024 | 0.441 | 0.314 | 0.302 | 0.300 | 11.37× | 3/3 |
| 32 → 64 | 3.241 | 0.461 | 1.520 | 1.323 | 1.192 | 1.116 | 7.03× | 0/3 |
| 512 → 1 | 2.517 | 0.057 | 1.472 | 0.687 | 0.674 | 0.671 | 44.05× | 3/3 |
| 512 → 64 | 5.443 | 0.495 | 2.050 | 1.725 | 1.564 | 1.498 | 10.99× | 0/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cuda trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 1 | 267.2 | 267.2 | — | — | — | 0.267 | 0.266–0.441 | — |
| cuda | 32 → 1 | 23.4 | 23.4 | — | — | — | 0.024 | 0.019–0.047 | 3/3 |
| cuda-host | 32 → 1 | 440.4 | 440.4 | — | — | — | 0.441 | 0.405–0.953 | 3/3 |
| cuda-upload | 32 → 1 | 314.2 | 314.2 | — | — | — | 0.314 | 0.307–0.321 | 3/3 |
| cuda-mixed | 32 → 1 | 302.1 | 302.1 | — | — | — | 0.302 | 0.302–0.306 | 3/3 |
| cuda-compute | 32 → 1 | 299.7 | 299.7 | — | — | — | 0.300 | 0.291–0.305 | 3/3 |
| cpu | 32 → 64 | 275.6 | 275.6 | 45.1 | 55.2 | 21.29 | 3.241 | 3.147–3.435 | — |
| cuda | 32 → 64 | 30.2 | 30.2 | 6.7 | 6.9 | 145.04 | 0.461 | 0.460–0.465 | 0/3 |
| cuda-host | 32 → 64 | 423.2 | 423.2 | 17.2 | 19.5 | 57.47 | 1.520 | 1.485–1.733 | 0/3 |
| cuda-upload | 32 → 64 | 269.9 | 269.9 | 16.2 | 22.4 | 59.86 | 1.323 | 1.304–1.423 | 0/3 |
| cuda-mixed | 32 → 64 | 275.5 | 275.5 | 14.5 | 17.3 | 68.79 | 1.192 | 1.189–1.498 | 0/3 |
| cuda-compute | 32 → 64 | 292.8 | 292.8 | 13.0 | 16.0 | 73.93 | 1.116 | 1.097–1.285 | 0/3 |
| cpu | 512 → 1 | 2516.7 | 2516.7 | — | — | — | 2.517 | 2.505–3.009 | — |
| cuda | 512 → 1 | 56.9 | 56.9 | — | — | — | 0.057 | 0.055–0.075 | 3/3 |
| cuda-host | 512 → 1 | 1471.4 | 1471.4 | — | — | — | 1.472 | 0.877–1.639 | 3/3 |
| cuda-upload | 512 → 1 | 686.5 | 686.5 | — | — | — | 0.687 | 0.678–0.694 | 3/3 |
| cuda-mixed | 512 → 1 | 673.4 | 673.4 | — | — | — | 0.674 | 0.670–0.680 | 3/3 |
| cuda-compute | 512 → 1 | 670.9 | 670.9 | — | — | — | 0.671 | 0.667–0.700 | 3/3 |
| cpu | 512 → 64 | 2492.1 | 2492.1 | 46.1 | 51.8 | 21.40 | 5.443 | 5.437–5.502 | — |
| cuda | 512 → 64 | 62.0 | 62.0 | 6.7 | 7.1 | 145.62 | 0.495 | 0.495–0.505 | 0/3 |
| cuda-host | 512 → 64 | 874.2 | 874.2 | 18.5 | 20.8 | 53.60 | 2.050 | 2.043–2.068 | 0/3 |
| cuda-upload | 512 → 64 | 673.7 | 673.7 | 15.9 | 23.1 | 59.91 | 1.725 | 1.712–1.739 | 0/3 |
| cuda-mixed | 512 → 64 | 677.0 | 677.0 | 14.0 | 16.5 | 70.77 | 1.564 | 1.554–2.062 | 0/3 |
| cuda-compute | 512 → 64 | 668.0 | 668.0 | 13.1 | 14.6 | 75.96 | 1.498 | 1.482–1.498 | 0/3 |
