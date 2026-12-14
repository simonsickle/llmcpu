# Choosing how many guesses to verify

For each task we measured three requests per engine. Engines ran in separate blocks.
Some low-priority compilation and kernel checks on efficiency cores overlapped the sweep.
Treat small differences as provisional. The CPU proposal variants reproduced the complete direct CPU token sequence in **117 of 117** comparisons across the three models and three tasks.
CUDA agreed on the copy tasks and on Inkling's code task. It diverged on the others.

On Qwen3.8, recent candidates with a time budget reduced the 96-token code task
from 19.63 to 8.16 seconds. The 4090 took 1.87 seconds. On Qwen4 the same CPU
combination completed the code task in 2.39 seconds versus 4.65 seconds for direct
decoding, with a 0.67-second CUDA baseline. For the ordinary 32 → 64 Qwen4 request,
recent candidates alone finished faster. On Inkling, all three proposal policies
slowed that request, though they saved time on copying and code.

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.766 | 1.416 | 1.416 | 1.473 | Paris |
| cpu-auto | 1.296 | 2.463 | 2.463 | 2.613 | Paris |
| cpu-seven | 0.748 | 1.642 | 1.642 | 1.937 | Paris |
| cpu-budget | 0.748 | 1.601 | 1.601 | 1.784 | Paris |
| cpu-recent | 0.776 | 1.828 | 1.828 | 1.950 | Paris |
| cpu-budget-recent | 0.767 | 1.613 | 1.613 | 1.789 | Paris |
| cuda | 6.847 | 7.019 | 7.019 | 7.044 | Paris |

| Tokens in → out | cpu end s | cpu-auto end s | cpu-seven end s | cpu-budget end s | cpu-recent end s | cpu-budget-recent end s | cuda end s | cpu / cpu-auto | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.308 | 2.648 | 3.693 | 2.725 | 2.363 | 2.506 | 0.469 | 1.25× | 7.05× | 3/3 |
| 21 code → 96 | 4.648 | 2.939 | 3.109 | 2.759 | 2.638 | 2.385 | 0.673 | 1.58× | 6.90× | 3/3 |
| 88 copy → 48 | 2.674 | 1.704 | 1.427 | 1.510 | 1.541 | 1.271 | 0.362 | 1.57× | 7.38× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-auto trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 240.2 | 240.2 | 47.3 | 55.3 | 20.54 | 3.308 | 3.222–3.616 | — |
| cpu-auto | 32 → 64 | 299.2 | 299.2 | 0.0 | 92.3 | 26.82 | 2.648 | 2.538–3.221 | 3/3 |
| cpu-seven | 32 → 64 | 276.0 | 276.0 | 0.0 | 149.9 | 18.34 | 3.693 | 3.575–4.216 | 3/3 |
| cpu-budget | 32 → 64 | 276.3 | 276.3 | 0.0 | 94.0 | 25.46 | 2.725 | 2.687–3.133 | 3/3 |
| cpu-recent | 32 → 64 | 259.1 | 259.1 | 0.0 | 93.4 | 29.95 | 2.363 | 2.308–2.796 | 3/3 |
| cpu-budget-recent | 32 → 64 | 300.6 | 300.6 | 0.0 | 103.9 | 28.23 | 2.506 | 2.491–2.755 | 3/3 |
| cuda | 32 → 64 | 38.1 | 38.1 | 6.6 | 6.9 | 146.13 | 0.469 | 0.455–0.509 | 0/3 |
| cpu | 21 code → 96 | 212.7 | 212.7 | 45.0 | 52.8 | 21.42 | 4.648 | 4.554–5.166 | — |
| cpu-auto | 21 code → 96 | 206.0 | 206.0 | 0.0 | 95.3 | 34.49 | 2.939 | 2.898–3.072 | 3/3 |
| cpu-seven | 21 code → 96 | 195.5 | 195.5 | 0.0 | 142.5 | 32.61 | 3.109 | 3.054–3.382 | 3/3 |
| cpu-budget | 21 code → 96 | 197.9 | 197.9 | 0.0 | 128.1 | 37.10 | 2.759 | 2.653–3.034 | 3/3 |
| cpu-recent | 21 code → 96 | 191.8 | 191.8 | 0.0 | 84.8 | 38.77 | 2.638 | 2.523–2.870 | 3/3 |
| cpu-budget-recent | 21 code → 96 | 187.0 | 187.0 | 0.0 | 122.3 | 43.03 | 2.385 | 2.314–2.522 | 3/3 |
| cuda | 21 code → 96 | 28.2 | 28.2 | 6.7 | 6.8 | 146.32 | 0.673 | 0.673–0.686 | 0/3 |
| cpu | 88 copy → 48 | 533.8 | 533.8 | 44.9 | 50.5 | 21.94 | 2.674 | 2.658–2.797 | — |
| cpu-auto | 88 copy → 48 | 532.3 | 532.3 | 0.0 | 96.2 | 40.11 | 1.704 | 1.696–1.785 | 3/3 |
| cpu-seven | 88 copy → 48 | 578.2 | 578.2 | 0.0 | 139.3 | 56.46 | 1.427 | 1.347–1.492 | 3/3 |
| cpu-budget | 88 copy → 48 | 541.2 | 541.2 | 0.0 | 142.3 | 50.14 | 1.510 | 1.408–1.515 | 3/3 |
| cpu-recent | 88 copy → 48 | 553.0 | 553.0 | 0.0 | 84.7 | 46.77 | 1.541 | 1.541–1.613 | 3/3 |
| cpu-budget-recent | 88 copy → 48 | 558.9 | 558.9 | 0.0 | 118.4 | 66.04 | 1.271 | 1.223–1.363 | 3/3 |
| cuda | 88 copy → 48 | 35.3 | 35.3 | 6.7 | 6.9 | 143.73 | 0.362 | 0.357–0.368 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-auto | 32 → 64 | 111 | 225 | 49.3% | 3/3 | +20.0% |
| cpu-auto | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +36.8% |
| cpu-auto | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +36.3% |
| cpu-seven | 32 → 64 | 114 | 483 | 23.6% | 3/3 | -11.6% |
| cpu-seven | 21 code → 96 | 222 | 429 | 51.7% | 3/3 | +33.1% |
| cpu-seven | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +46.6% |
| cpu-budget | 32 → 64 | 98 | 171 | 57.3% | 3/3 | +17.6% |
| cpu-budget | 21 code → 96 | 214 | 261 | 82.0% | 3/3 | +40.6% |
| cpu-budget | 88 copy → 48 | 120 | 120 | 100.0% | 3/3 | +43.5% |
| cpu-recent | 32 → 64 | 111 | 225 | 49.3% | 3/3 | +28.6% |
| cpu-recent | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +43.2% |
| cpu-recent | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +42.4% |
| cpu-budget-recent | 32 → 64 | 108 | 182 | 59.3% | 3/3 | +24.2% |
| cpu-budget-recent | 21 code → 96 | 219 | 268 | 81.7% | 3/3 | +48.7% |
| cpu-budget-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +52.5% |

## qwen38

GGUF `Qwen3.8-27B-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.321 | 2.112 | 2.112 | 2.320 | Paris |
| cpu-auto | 0.611 | 4.992 | 4.992 | 5.338 | Paris |
| cpu-seven | 0.509 | 2.442 | 2.442 | 2.862 | Paris |
| cpu-budget | 0.504 | 2.619 | 2.619 | 2.986 | Paris |
| cpu-recent | 0.406 | 2.169 | 2.169 | 2.432 | Paris |
| cpu-budget-recent | 0.448 | 2.353 | 2.353 | 2.696 | Paris |
| cuda | 6.589 | 6.660 | 6.660 | 6.704 | Paris |

| Tokens in → out | cpu end s | cpu-auto end s | cpu-seven end s | cpu-budget end s | cpu-recent end s | cpu-budget-recent end s | cuda end s | cpu / cpu-auto | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 13.349 | 8.160 | 9.351 | 7.534 | 7.298 | 6.860 | 1.282 | 1.64× | 10.41× | 3/3 |
| 21 code → 96 | 19.629 | 10.463 | 11.609 | 9.723 | 9.378 | 8.164 | 1.870 | 1.88× | 10.50× | 3/3 |
| 88 copy → 48 | 10.958 | 5.536 | 4.114 | 4.312 | 4.984 | 3.485 | 0.959 | 1.98× | 11.43× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-auto trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 610.6 | 610.6 | 200.6 | 216.2 | 4.95 | 13.349 | 13.331–13.440 | — |
| cpu-auto | 32 → 64 | 631.8 | 631.8 | 0.1 | 350.6 | 8.36 | 8.160 | 7.633–8.280 | 3/3 |
| cpu-seven | 32 → 64 | 648.2 | 648.2 | 0.1 | 471.9 | 7.24 | 9.351 | 8.939–9.651 | 3/3 |
| cpu-budget | 32 → 64 | 670.2 | 670.2 | 0.0 | 346.2 | 9.18 | 7.534 | 6.929–7.592 | 3/3 |
| cpu-recent | 32 → 64 | 630.7 | 630.7 | 0.1 | 321.3 | 9.42 | 7.298 | 7.026–7.875 | 3/3 |
| cpu-budget-recent | 32 → 64 | 664.0 | 664.0 | 0.1 | 304.3 | 10.12 | 6.860 | 6.792–7.414 | 3/3 |
| cuda | 32 → 64 | 60.7 | 60.7 | 19.3 | 19.6 | 51.58 | 1.282 | 1.265–1.316 | 0/3 |
| cpu | 21 code → 96 | 500.7 | 500.7 | 200.0 | 213.8 | 4.97 | 19.629 | 19.616–19.714 | — |
| cpu-auto | 21 code → 96 | 530.6 | 530.6 | 0.0 | 334.2 | 9.57 | 10.463 | 9.278–11.277 | 3/3 |
| cpu-seven | 21 code → 96 | 511.9 | 511.9 | 0.0 | 435.3 | 8.57 | 11.609 | 11.410–11.668 | 3/3 |
| cpu-budget | 21 code → 96 | 534.8 | 534.8 | 0.0 | 406.5 | 10.34 | 9.723 | 9.590–9.908 | 3/3 |
| cpu-recent | 21 code → 96 | 507.5 | 507.5 | 0.1 | 337.3 | 10.71 | 9.378 | 9.350–10.183 | 3/3 |
| cpu-budget-recent | 21 code → 96 | 528.7 | 528.7 | 0.0 | 322.2 | 12.43 | 8.164 | 8.142–8.885 | 3/3 |
| cuda | 21 code → 96 | 30.4 | 30.4 | 19.3 | 19.6 | 51.63 | 1.870 | 1.870–1.883 | 0/3 |
| cpu | 88 copy → 48 | 1490.1 | 1490.1 | 200.2 | 215.4 | 4.96 | 10.958 | 10.942–10.978 | — |
| cpu-auto | 88 copy → 48 | 1606.6 | 1606.6 | 0.1 | 334.4 | 12.63 | 5.536 | 5.235–6.029 | 3/3 |
| cpu-seven | 88 copy → 48 | 1542.6 | 1542.6 | 0.0 | 418.1 | 18.28 | 4.114 | 4.096–5.011 | 3/3 |
| cpu-budget | 88 copy → 48 | 1729.0 | 1729.0 | 0.0 | 417.3 | 18.20 | 4.312 | 4.001–5.029 | 3/3 |
| cpu-recent | 88 copy → 48 | 1570.6 | 1570.6 | 0.0 | 283.3 | 14.60 | 4.984 | 4.721–5.101 | 3/3 |
| cpu-budget-recent | 88 copy → 48 | 1486.6 | 1486.6 | 0.0 | 333.4 | 23.52 | 3.485 | 3.435–3.536 | 3/3 |
| cuda | 88 copy → 48 | 46.8 | 46.8 | 19.3 | 19.6 | 51.54 | 0.959 | 0.958–0.966 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-auto | 32 → 64 | 120 | 204 | 58.8% | 3/3 | +38.9% |
| cpu-auto | 21 code → 96 | 190 | 276 | 68.8% | 3/3 | +46.7% |
| cpu-auto | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +49.5% |
| cpu-seven | 32 → 64 | 129 | 396 | 32.6% | 3/3 | +30.0% |
| cpu-seven | 21 code → 96 | 207 | 525 | 39.4% | 3/3 | +40.9% |
| cpu-seven | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +62.5% |
| cpu-budget | 32 → 64 | 129 | 197 | 65.5% | 3/3 | +43.6% |
| cpu-budget | 21 code → 96 | 204 | 313 | 65.2% | 3/3 | +50.5% |
| cpu-budget | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +60.7% |
| cpu-recent | 32 → 64 | 115 | 218 | 52.8% | 3/3 | +45.3% |
| cpu-recent | 21 code → 96 | 189 | 279 | 67.7% | 3/3 | +52.2% |
| cpu-recent | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +54.5% |
| cpu-budget-recent | 32 → 64 | 122 | 218 | 56.0% | 3/3 | +48.6% |
| cpu-budget-recent | 21 code → 96 | 204 | 346 | 59.0% | 3/3 | +58.4% |
| cpu-budget-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +68.2% |

## inkling2

GGUF `Inkling-2-Mini-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.354 | 2.188 | 4.607 | 4.732 | Paris |
| cpu-auto | 0.611 | 2.848 | 4.888 | 5.040 | Paris |
| cpu-seven | 0.556 | 2.203 | 4.881 | 4.881 | Paris |
| cpu-budget | 0.535 | 2.223 | 4.474 | 4.474 | Paris |
| cuda | 6.759 | 6.876 | 7.117 | 7.133 | Paris |

| Tokens in → out | cpu end s | cpu-auto end s | cpu-seven end s | cpu-budget end s | cuda end s | cpu / cpu-auto | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.722 | 4.153 | 5.742 | 4.724 | 0.559 | 0.90× | 6.66× | 3/3 |
| 26 code → 96 | 5.333 | 3.513 | 3.459 | 3.526 | 0.802 | 1.52× | 6.65× | 3/3 |
| 92 copy → 48 | 3.402 | 2.418 | 2.404 | 2.516 | 0.451 | 1.41× | 7.55× | 3/3 |

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-auto trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 423.3 | 423.3 | 50.9 | 58.3 | 19.10 | 3.722 | 3.666–3.927 | — |
| cpu-auto | 32 → 64 | 436.8 | 436.8 | 0.0 | 153.0 | 16.93 | 4.153 | 4.073–4.294 | 3/3 |
| cpu-seven | 32 → 64 | 466.3 | 466.3 | 0.0 | 218.0 | 12.20 | 5.742 | 5.468–5.785 | 3/3 |
| cpu-budget | 32 → 64 | 501.3 | 501.3 | 0.1 | 165.2 | 14.82 | 4.724 | 4.717–4.827 | 3/3 |
| cuda | 32 → 64 | 57.2 | 57.2 | 7.7 | 7.9 | 125.68 | 0.559 | 0.558–0.561 | 0/3 |
| cpu | 26 code → 96 | 401.9 | 508.1 | 51.1 | 58.7 | 19.14 | 5.333 | 5.323–5.444 | — |
| cpu-auto | 26 code → 96 | 368.9 | 505.4 | 0.0 | 145.6 | 30.22 | 3.513 | 3.504–3.699 | 3/3 |
| cpu-seven | 26 code → 96 | 380.2 | 580.8 | 0.0 | 209.4 | 30.86 | 3.459 | 3.432–3.803 | 3/3 |
| cpu-budget | 26 code → 96 | 392.0 | 582.8 | 0.0 | 215.1 | 30.15 | 3.526 | 3.517–3.680 | 3/3 |
| cuda | 26 code → 96 | 55.2 | 82.8 | 7.7 | 7.9 | 126.92 | 0.802 | 0.800–0.821 | 3/3 |
| cpu | 92 copy → 48 | 924.1 | 924.1 | 51.5 | 60.8 | 18.81 | 3.402 | 3.398–3.493 | — |
| cpu-auto | 92 copy → 48 | 987.0 | 987.0 | 0.0 | 145.8 | 32.94 | 2.418 | 2.414–2.501 | 3/3 |
| cpu-seven | 92 copy → 48 | 916.9 | 916.9 | 0.0 | 211.3 | 31.57 | 2.404 | 2.397–2.479 | 3/3 |
| cpu-budget | 92 copy → 48 | 957.2 | 957.2 | 0.0 | 223.8 | 29.98 | 2.516 | 2.493–2.586 | 3/3 |
| cuda | 92 copy → 48 | 74.3 | 74.3 | 7.8 | 8.0 | 124.32 | 0.451 | 0.447–0.459 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-auto | 32 → 64 | 111 | 300 | 37.0% | 3/3 | -11.6% |
| cpu-auto | 26 code → 96 | 219 | 255 | 85.9% | 3/3 | +34.1% |
| cpu-auto | 92 copy → 48 | 111 | 114 | 97.4% | 3/3 | +28.9% |
| cpu-seven | 32 → 64 | 114 | 492 | 23.2% | 3/3 | -54.3% |
| cpu-seven | 26 code → 96 | 240 | 300 | 80.0% | 3/3 | +35.1% |
| cpu-seven | 92 copy → 48 | 120 | 141 | 85.1% | 3/3 | +29.3% |
| cpu-budget | 32 → 64 | 99 | 219 | 45.2% | 3/3 | -26.9% |
| cpu-budget | 26 code → 96 | 237 | 270 | 87.8% | 3/3 | +33.9% |
| cpu-budget | 92 copy → 48 | 120 | 129 | 93.0% | 3/3 | +26.0% |
