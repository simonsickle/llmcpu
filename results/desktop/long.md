# Long-context inference

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 8,192 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.368 | 1.984 | 4.557 | 4.669 | Paris |
| cuda | 6.642 | 6.762 | 6.999 | 7.015 | Paris |

| Tokens in → out | cpu end s | cuda end s | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|
| 4096 → 512 | 64.394 | 5.135 | 12.54× | 0/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cuda trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 4096 → 512 | 31275.8 | 31275.8 | 63.2 | 71.1 | 15.50 | 64.394 | 64.063–65.311 | — |
| cuda | 4096 → 512 | 923.7 | 923.7 | 8.2 | 8.4 | 121.35 | 5.135 | 5.124–5.138 | 0/3 |

### Distance to 1,000× CUDA speed

TTFT ratio divides CPU latency by CUDA latency. Decode ratio divides CUDA tokens/s by CPU tokens/s. A ratio above one means CUDA is faster. The time budget is CUDA end time divided by the target factor. The last column divides CPU end time by that budget.

| In → out | TTFT ratio | Decode ratio | CPU end ms | CUDA end ms | Budget ms | CPU speedup still needed |
|---|---:|---:|---:|---:|---:|---:|
| 4096 → 512 | 33.86× | 7.83× | 64394.1 | 5134.9 | 5.1349 | 12,540.5× |

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 8,192 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.710 | 1.355 | 1.355 | 1.411 | Paris |
| cuda | 9.069 | 9.279 | 9.279 | 9.302 | Paris |

| Tokens in → out | cpu end s | cuda end s | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|
| 4096 → 512 | 48.244 | 4.001 | 12.06× | 0/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cuda trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 4096 → 512 | 22426.2 | 22426.2 | 49.8 | 55.4 | 19.79 | 48.244 | 48.098–50.552 | — |
| cuda | 4096 → 512 | 451.4 | 451.4 | 6.9 | 7.0 | 143.97 | 4.001 | 3.999–4.285 | 0/3 |

### Distance to 1,000× CUDA speed

TTFT ratio divides CPU latency by CUDA latency. Decode ratio divides CUDA tokens/s by CPU tokens/s. A ratio above one means CUDA is faster. The time budget is CUDA end time divided by the target factor. The last column divides CPU end time by that budget.

| In → out | TTFT ratio | Decode ratio | CPU end ms | CUDA end ms | Budget ms | CPU speedup still needed |
|---|---:|---:|---:|---:|---:|---:|
| 4096 → 512 | 49.69× | 7.27× | 48244.0 | 4000.6 | 4.0006 | 12,059.1× |

## qwen38

GGUF `Qwen3.8-27B-Q4_K_M.gguf`, context window of 8,192 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.369 | 2.480 | 2.480 | 2.679 | Paris |
| cuda | 6.512 | 6.566 | 6.566 | 6.592 | Paris |

| Tokens in → out | cpu end s | cuda end s | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|
| 4096 → 512 | 191.818 | 11.216 | 17.10× | 0/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cuda trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 4096 → 512 | 78159.0 | 78159.0 | 219.7 | 236.2 | 4.52 | 191.818 | 190.802–193.618 | — |
| cuda | 4096 → 512 | 1150.4 | 1150.4 | 19.7 | 19.9 | 50.76 | 11.216 | 11.215–11.252 | 0/3 |

### Distance to 1,000× CUDA speed

TTFT ratio divides CPU latency by CUDA latency. Decode ratio divides CUDA tokens/s by CPU tokens/s. A ratio above one means CUDA is faster. The time budget is CUDA end time divided by the target factor. The last column divides CPU end time by that budget.

| In → out | TTFT ratio | Decode ratio | CPU end ms | CUDA end ms | Budget ms | CPU speedup still needed |
|---|---:|---:|---:|---:|---:|---:|
| 4096 → 512 | 67.94× | 11.24× | 191818.4 | 11215.9 | 11.2159 | 17,102.4× |
