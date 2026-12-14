# Bounded vocabulary screening

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

CPU-exact uses the [reversible layouts](reversible.md) selected by `--exact-pack`. Inkling combines compact FP32 words with the joint Q8_0 dictionaries. Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its measured layout by default. CPU-exact alone still produces every vocabulary score.

Fit optimizes the same three-bit codes and scales offline, penalizing error in eight calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with the original weights. See the [same-input bound checks](screen-fit.md).

Subspace uses a three-bit search matrix with eight calibrated directions. Pack-screen3 and pack-subspace combine the corresponding search with reversible layouts. The search can omit losing rows and requires greedy decoding.

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.655 | 1.239 | 1.239 | 1.341 | Paris |
| cpu-pack-subspace | 0.679 | 1.299 | 1.299 | 1.380 | Paris |
| cpu-pack-fit | 0.855 | 1.417 | 1.417 | 1.495 | Paris |
| cuda | 8.712 | 8.918 | 8.918 | 8.987 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-subspace end s | cpu-pack-fit end s | cuda end s | cpu-exact / cpu-pack-subspace | Same IDs |
|---|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 0.908 | 0.886 | 0.870 | 0.141 | 1.03× | 4/4 |
| 32 → 128 | 5.986 | 5.516 | 5.514 | 0.887 | 1.09× | 4/4 |
| 512 → 16 | 2.994 | 2.921 | 2.912 | 0.174 | 1.02× | 4/4 |
| 512 → 128 | 7.994 | 7.676 | 7.579 | 0.925 | 1.04× | 4/4 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-subspace trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 245.2 | 245.2 | 43.5 | 49.6 | 22.64 | 0.908 | 0.892–1.229 | — |
| cpu-pack-subspace | 32 → 16 | 259.9 | 259.9 | 40.5 | 50.4 | 23.83 | 0.886 | 0.845–1.168 | 4/4 |
| cpu-pack-fit | 32 → 16 | 254.2 | 254.2 | 40.7 | 47.3 | 23.99 | 0.870 | 0.867–1.143 | 4/4 |
| cuda | 32 → 16 | 33.8 | 33.8 | 6.6 | 13.9 | 140.21 | 0.141 | 0.134–0.209 | 4/4 |
| cpu-exact | 32 → 128 | 236.5 | 236.5 | 43.7 | 51.5 | 22.09 | 5.986 | 5.936–6.276 | — |
| cpu-pack-subspace | 32 → 128 | 229.0 | 229.0 | 40.5 | 46.1 | 24.08 | 5.516 | 5.450–5.758 | 4/4 |
| cpu-pack-fit | 32 → 128 | 257.1 | 257.1 | 40.4 | 46.5 | 24.17 | 5.514 | 5.471–5.856 | 4/4 |
| cuda | 32 → 128 | 27.5 | 27.5 | 6.7 | 6.9 | 148.96 | 0.887 | 0.880–0.898 | 0/4 |
| cpu-exact | 512 → 16 | 2228.0 | 2228.0 | 44.8 | 58.1 | 21.70 | 2.994 | 2.898–3.254 | — |
| cpu-pack-subspace | 512 → 16 | 2280.8 | 2280.8 | 41.5 | 51.5 | 22.99 | 2.921 | 2.842–3.439 | 4/4 |
| cpu-pack-fit | 512 → 16 | 2275.6 | 2275.6 | 41.4 | 48.2 | 23.72 | 2.912 | 2.829–3.137 | 4/4 |
| cuda | 512 → 16 | 63.4 | 63.4 | 6.7 | 14.8 | 138.43 | 0.174 | 0.169–0.184 | 4/4 |
| cpu-exact | 512 → 128 | 2224.5 | 2224.5 | 44.6 | 50.2 | 21.99 | 7.994 | 7.952–8.405 | — |
| cpu-pack-subspace | 512 → 128 | 2283.6 | 2283.6 | 41.3 | 47.5 | 23.69 | 7.676 | 7.563–7.782 | 4/4 |
| cpu-pack-fit | 512 → 128 | 2216.7 | 2216.7 | 41.4 | 47.6 | 23.70 | 7.579 | 7.568–7.645 | 4/4 |
| cuda | 512 → 128 | 61.9 | 61.9 | 6.7 | 7.0 | 147.22 | 0.925 | 0.924–0.934 | 0/4 |

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-exact | 0.345 | 1.885 | 4.207 | 4.317 | Paris |
| cpu-pack-subspace | 0.383 | 1.666 | 3.906 | 4.019 | Paris |
| cpu-pack-fit | 0.357 | 1.642 | 3.872 | 3.988 | Paris |
| cuda | 6.733 | 6.872 | 7.183 | 7.199 | Paris |

| Tokens in → out | cpu-exact end s | cpu-pack-subspace end s | cpu-pack-fit end s | cuda end s | cpu-exact / cpu-pack-subspace | Same IDs |
|---|---:|---:|---:|---:|---:|---:|
| 32 → 16 | 1.155 | 1.152 | 1.161 | 0.190 | 1.00× | 4/4 |
| 32 → 128 | 6.815 | 6.522 | 6.484 | 1.063 | 1.04× | 4/4 |
| 512 → 16 | 4.235 | 4.257 | 4.207 | 0.247 | 0.99× | 4/4 |
| 512 → 128 | 10.239 | 10.258 | 9.846 | 1.126 | 1.00× | 4/4 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-exact and cpu-pack-subspace trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-exact | 32 → 16 | 419.9 | 419.9 | 48.6 | 55.2 | 20.26 | 1.155 | 1.139–1.323 | — |
| cpu-pack-subspace | 32 → 16 | 434.9 | 434.9 | 47.0 | 52.9 | 20.87 | 1.152 | 1.108–1.304 | 4/4 |
| cpu-pack-fit | 32 → 16 | 434.9 | 434.9 | 46.6 | 54.5 | 20.67 | 1.161 | 1.131–1.271 | 4/4 |
| cuda | 32 → 16 | 54.8 | 54.8 | 7.8 | 27.7 | 109.48 | 0.190 | 0.185–0.198 | 0/4 |
| cpu-exact | 32 → 128 | 405.8 | 405.8 | 49.3 | 56.3 | 19.80 | 6.815 | 6.727–6.969 | — |
| cpu-pack-subspace | 32 → 128 | 414.3 | 414.3 | 47.3 | 54.0 | 20.78 | 6.522 | 6.479–6.775 | 4/4 |
| cpu-pack-fit | 32 → 128 | 407.0 | 407.0 | 47.0 | 53.0 | 20.87 | 6.484 | 6.455–6.614 | 4/4 |
| cuda | 32 → 128 | 59.3 | 59.3 | 7.8 | 7.9 | 126.48 | 1.063 | 1.056–1.082 | 0/4 |
| cpu-exact | 512 → 16 | 3421.0 | 3421.0 | 52.0 | 66.1 | 18.73 | 4.235 | 4.154–4.499 | — |
| cpu-pack-subspace | 512 → 16 | 3480.3 | 3480.3 | 50.0 | 67.7 | 19.26 | 4.257 | 4.170–4.504 | 4/4 |
| cpu-pack-fit | 512 → 16 | 3439.2 | 3439.2 | 50.0 | 61.0 | 19.55 | 4.207 | 4.112–4.485 | 4/4 |
| cuda | 512 → 16 | 115.9 | 115.9 | 7.8 | 19.6 | 114.88 | 0.247 | 0.242–0.253 | 4/4 |
| cpu-exact | 512 → 128 | 3450.7 | 3450.7 | 52.1 | 60.2 | 18.72 | 10.239 | 10.166–10.400 | — |
| cpu-pack-subspace | 512 → 128 | 3776.8 | 3776.8 | 50.1 | 56.0 | 19.64 | 10.258 | 9.906–10.454 | 4/4 |
| cpu-pack-fit | 512 → 128 | 3392.6 | 3392.6 | 50.0 | 55.7 | 19.67 | 9.846 | 9.826–9.878 | 4/4 |
| cuda | 512 → 128 | 108.5 | 108.5 | 7.9 | 8.1 | 124.81 | 1.126 | 1.125–1.136 | 0/4 |
