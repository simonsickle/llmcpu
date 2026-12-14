# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

CPU-exact uses the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. The CPU still produces every vocabulary score.

Mixed assigns three bits to eight calibrated positions in each group of 32 and two to the remaining positions. Pack-mixed adds reversible weight layouts. Both recheck every candidate with the original weights. See [mixed bound checks](screen-mixed.md).

Subspace uses a three-bit search matrix with eight calibrated directions. Pack-screen3 and pack-subspace combine the corresponding search with reversible layouts. Every screened result omits rows and is restricted to greedy decoding.

Screen and fast-screen use four bits. Screen3 uses three. Each estimates which rows qualify for scoring with the original weights. See the [same-input bound checks](screen.md). Its one-time preparation and disk space are separate from request times.

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.397 | 2.384 | 5.253 | 5.366 | Paris |
| cpu-pack-subspace | 0.372 | 1.636 | 3.953 | 4.071 | Paris |
| cpu-pack-mixed | 0.367 | 1.631 | 3.891 | 4.000 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-subspace end s | cpu-pack-mixed end s | cpu-exact / cpu-pack-subspace | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 16 | 1.183 | 1.179 | 1.150 | 1.00× | 4/4 |
| 32 → 128 | 6.903 | 6.546 | 6.733 | 1.05× | 4/4 |
| 512 → 16 | 4.652 | 4.285 | 4.151 | 1.09× | 4/4 |
| 512 → 128 | 10.305 | 10.062 | 10.067 | 1.02× | 4/4 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-subspace trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 430.2 | 430.2 | 49.3 | 55.9 | 19.89 | 1.183 | 1.165–1.575 | — |
| cpu-pack-subspace | 32 → 16 | 458.3 | 458.3 | 47.0 | 53.0 | 20.82 | 1.179 | 1.104–1.340 | 4/4 |
| cpu-pack-mixed | 32 → 16 | 433.2 | 433.2 | 46.2 | 52.4 | 20.93 | 1.150 | 1.123–1.303 | 4/4 |
| cpu-exact | 32 → 128 | 443.5 | 443.5 | 49.4 | 56.8 | 19.63 | 6.903 | 6.851–7.235 | — |
| cpu-pack-subspace | 32 → 128 | 414.9 | 414.9 | 47.1 | 53.5 | 20.74 | 6.546 | 6.448–6.573 | 4/4 |
| cpu-pack-mixed | 32 → 128 | 426.2 | 426.2 | 49.7 | 55.3 | 20.19 | 6.733 | 6.674–6.809 | 4/4 |
| cpu-exact | 512 → 16 | 3723.3 | 3723.3 | 55.9 | 76.3 | 17.16 | 4.652 | 4.432–4.930 | — |
| cpu-pack-subspace | 512 → 16 | 3498.8 | 3498.8 | 50.0 | 62.4 | 19.59 | 4.285 | 4.117–4.321 | 4/4 |
| cpu-pack-mixed | 512 → 16 | 3364.8 | 3364.8 | 49.9 | 62.1 | 19.25 | 4.151 | 4.112–4.287 | 4/4 |
| cpu-exact | 512 → 128 | 3426.9 | 3426.9 | 52.5 | 59.4 | 18.49 | 10.305 | 10.136–10.451 | — |
| cpu-pack-subspace | 512 → 128 | 3500.0 | 3500.0 | 50.0 | 58.6 | 19.29 | 10.062 | 9.878–10.225 | 4/4 |
| cpu-pack-mixed | 512 → 128 | 3398.6 | 3398.6 | 52.1 | 59.2 | 18.96 | 10.067 | 10.041–10.158 | 4/4 |

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.976 | 1.538 | 1.538 | 1.697 | Paris |
| cpu-pack-subspace | 0.886 | 1.548 | 1.548 | 1.634 | Paris |
| cpu-pack-mixed | 0.873 | 1.474 | 1.474 | 1.559 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-subspace end s | cpu-pack-mixed end s | cpu-exact / cpu-pack-subspace | Same IDs |
|---|---:|---:|---:|---:|---:|
| 32 → 16 | 0.935 | 0.878 | 0.926 | 1.07× | 4/4 |
| 32 → 128 | 5.925 | 5.524 | 6.012 | 1.07× | 4/4 |
| 512 → 16 | 3.088 | 2.865 | 2.944 | 1.08× | 4/4 |
| 512 → 128 | 8.120 | 7.584 | 8.113 | 1.07× | 4/4 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-subspace trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 271.1 | 271.1 | 44.0 | 53.4 | 22.34 | 0.935 | 0.923–1.233 | — |
| cpu-pack-subspace | 32 → 16 | 252.2 | 252.2 | 40.7 | 49.6 | 23.84 | 0.878 | 0.865–1.153 | 4/4 |
| cpu-pack-mixed | 32 → 16 | 251.0 | 251.0 | 45.1 | 50.4 | 22.24 | 0.926 | 0.907–1.232 | 4/4 |
| cpu-exact | 32 → 128 | 258.4 | 258.4 | 43.8 | 50.2 | 22.41 | 5.925 | 5.893–6.275 | — |
| cpu-pack-subspace | 32 → 128 | 256.4 | 256.4 | 40.4 | 46.3 | 24.09 | 5.524 | 5.461–5.815 | 4/4 |
| cpu-pack-mixed | 32 → 128 | 248.5 | 248.5 | 44.6 | 51.5 | 22.04 | 6.012 | 5.914–6.183 | 4/4 |
| cpu-exact | 512 → 16 | 2379.5 | 2379.5 | 44.8 | 62.6 | 21.21 | 3.088 | 2.897–3.953 | — |
| cpu-pack-subspace | 512 → 16 | 2236.5 | 2236.5 | 41.3 | 49.1 | 23.88 | 2.865 | 2.829–3.228 | 4/4 |
| cpu-pack-mixed | 512 → 16 | 2250.6 | 2250.6 | 46.2 | 57.5 | 21.62 | 2.944 | 2.811–3.341 | 4/4 |
| cpu-exact | 512 → 128 | 2228.7 | 2228.7 | 45.0 | 51.6 | 21.66 | 8.120 | 8.058–8.347 | — |
| cpu-pack-subspace | 512 → 128 | 2210.8 | 2210.8 | 41.4 | 47.7 | 23.63 | 7.584 | 7.484–7.731 | 4/4 |
| cpu-pack-mixed | 512 → 128 | 2297.8 | 2297.8 | 44.2 | 52.9 | 22.20 | 8.113 | 7.924–8.326 | 4/4 |
