# Local inference latency

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Fifteen allows up to 15 sequential Qwen proposals. Budget-long can stop before that cap. The draft must earn back every extra step through accepted target tokens.

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-budget | 0.734 | 1.687 | 1.687 | 1.876 | Paris |
| cpu-budget-long | 0.743 | 1.613 | 1.613 | 1.790 | Paris |
| cpu-budget-recent | 0.747 | 1.920 | 1.920 | 2.088 | Paris |
| cpu-budget-long-recent | 0.721 | 1.543 | 1.543 | 1.699 | Paris |
| cpu-fifteen | 0.765 | 1.747 | 1.747 | 2.219 | Paris |
| cuda | 6.866 | 6.994 | 6.994 | 7.013 | Paris |

| Tokens in → out | cpu-budget end s | cpu-budget-long end s | cpu-budget-recent end s | cpu-budget-long-recent end s | cpu-fifteen end s | cuda end s | cpu-budget / cpu-budget-long | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 2.851 | 2.744 | 2.408 | 2.306 | 5.703 | 0.475 | 1.04× | 3/3 |
| 21 code → 96 | 2.739 | 2.798 | 2.456 | 2.459 | 4.822 | 0.675 | 0.98× | 3/3 |
| 88 copy → 48 | 1.502 | 1.431 | 1.256 | 1.274 | 1.412 | 0.362 | 1.05× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-budget and cpu-budget-long trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-budget |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-budget | 32 → 64 | 298.9 | 298.9 | 0.1 | 106.3 | 132.9 | 24.50 | 2.851 | 2.744–3.408 | — |
| cpu-budget-long | 32 → 64 | 301.4 | 301.4 | 0.0 | 100.4 | 116.6 | 25.80 | 2.744 | 2.699–3.041 | 3/3 |
| cpu-budget-recent | 32 → 64 | 266.8 | 266.8 | 0.0 | 93.5 | 159.4 | 29.42 | 2.408 | 2.342–2.917 | 3/3 |
| cpu-budget-long-recent | 32 → 64 | 269.7 | 269.7 | 0.0 | 89.9 | 105.4 | 30.69 | 2.306 | 2.295–2.856 | 3/3 |
| cpu-fifteen | 32 → 64 | 281.3 | 281.3 | 0.0 | 243.2 | 321.8 | 11.59 | 5.703 | 5.655–6.325 | 3/3 |
| cuda | 32 → 64 | 34.3 | 34.3 | 6.6 | 6.8 | 24.1 | 144.41 | 0.475 | 0.465–0.556 | 0/3 |
| cpu-budget | 21 code → 96 | 186.2 | 186.2 | 0.0 | 132.1 | 171.7 | 37.15 | 2.739 | 2.714–2.951 | — |
| cpu-budget-long | 21 code → 96 | 226.3 | 226.3 | 0.0 | 126.4 | 167.2 | 36.94 | 2.798 | 2.662–2.879 | 3/3 |
| cpu-budget-recent | 21 code → 96 | 211.8 | 211.8 | 0.0 | 123.6 | 154.4 | 42.34 | 2.456 | 2.290–2.536 | 3/3 |
| cpu-budget-long-recent | 21 code → 96 | 217.4 | 217.4 | 0.0 | 126.4 | 189.6 | 42.39 | 2.459 | 2.354–2.586 | 3/3 |
| cpu-fifteen | 21 code → 96 | 220.7 | 220.7 | 0.0 | 235.7 | 299.3 | 20.65 | 4.822 | 4.776–5.372 | 3/3 |
| cuda | 21 code → 96 | 28.6 | 28.6 | 6.7 | 6.9 | 21.8 | 146.91 | 0.675 | 0.674–0.685 | 0/3 |
| cpu-budget | 88 copy → 48 | 586.3 | 586.3 | 0.0 | 141.2 | 148.6 | 51.35 | 1.502 | 1.441–1.583 | — |
| cpu-budget-long | 88 copy → 48 | 529.9 | 529.9 | 0.0 | 135.0 | 197.0 | 52.78 | 1.431 | 1.385–1.482 | 3/3 |
| cpu-budget-recent | 88 copy → 48 | 543.4 | 543.4 | 0.0 | 119.1 | 120.6 | 66.00 | 1.256 | 1.233–1.310 | 3/3 |
| cpu-budget-long-recent | 88 copy → 48 | 580.3 | 580.3 | 0.0 | 130.5 | 186.1 | 76.86 | 1.274 | 1.161–1.374 | 3/3 |
| cpu-fifteen | 88 copy → 48 | 546.5 | 546.5 | 0.0 | 228.5 | 258.4 | 54.32 | 1.412 | 1.366–1.451 | 3/3 |
| cuda | 88 copy → 48 | 34.7 | 34.7 | 6.7 | 6.9 | 21.3 | 143.50 | 0.362 | 0.359–0.367 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu-budget | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-budget | 32 → 64 | 97 | 171 | 56.7% | 3/3 | +0.0% |
| cpu-budget | 21 code → 96 | 214 | 261 | 82.0% | 3/3 | +0.0% |
| cpu-budget | 88 copy → 48 | 120 | 120 | 100.0% | 3/3 | +0.0% |
| cpu-budget-long | 32 → 64 | 99 | 171 | 57.9% | 3/3 | +3.8% |
| cpu-budget-long | 21 code → 96 | 214 | 261 | 82.0% | 3/3 | -2.1% |
| cpu-budget-long | 88 copy → 48 | 124 | 124 | 100.0% | 3/3 | +4.8% |
| cpu-budget-recent | 32 → 64 | 107 | 185 | 57.8% | 3/3 | +15.5% |
| cpu-budget-recent | 21 code → 96 | 219 | 268 | 81.7% | 3/3 | +10.3% |
| cpu-budget-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +16.4% |
| cpu-budget-long-recent | 32 → 64 | 107 | 185 | 57.8% | 3/3 | +19.1% |
| cpu-budget-long-recent | 21 code → 96 | 219 | 288 | 76.0% | 3/3 | +10.2% |
| cpu-budget-long-recent | 88 copy → 48 | 128 | 131 | 97.7% | 3/3 | +15.2% |
| cpu-fifteen | 32 → 64 | 114 | 933 | 12.2% | 3/3 | -100.0% |
| cpu-fifteen | 21 code → 96 | 225 | 852 | 26.4% | 3/3 | -76.0% |
| cpu-fifteen | 88 copy → 48 | 129 | 141 | 91.5% | 3/3 | +6.0% |

## qwen38

GGUF `Qwen3.8-27B-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu-budget | 0.507 | 2.301 | 2.301 | 2.659 | Paris |
| cpu-budget-long | 0.546 | 2.382 | 2.382 | 2.762 | Paris |
| cpu-budget-recent | 0.464 | 2.320 | 2.320 | 2.682 | Paris |
| cpu-budget-long-recent | 0.444 | 2.446 | 2.446 | 2.797 | Paris |
| cpu-fifteen | 0.517 | 2.884 | 2.884 | 3.593 | Paris |
| cuda | 6.701 | 6.770 | 6.770 | 6.813 | Paris |

| Tokens in → out | cpu-budget end s | cpu-budget-long end s | cpu-budget-recent end s | cpu-budget-long-recent end s | cpu-fifteen end s | cuda end s | cpu-budget / cpu-budget-long | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 7.191 | 7.225 | 6.869 | 6.892 | 14.043 | 1.262 | 1.00× | 3/3 |
| 21 code → 96 | 9.709 | 9.619 | 8.497 | 8.993 | 17.101 | 1.873 | 1.01× | 3/3 |
| 88 copy → 48 | 4.058 | 3.619 | 3.548 | 3.197 | 3.564 | 0.966 | 1.12× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu-budget and cpu-budget-long trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu-budget |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu-budget | 32 → 64 | 631.8 | 631.8 | 0.1 | 359.8 | 714.9 | 9.58 | 7.191 | 6.894–8.193 | — |
| cpu-budget-long | 32 → 64 | 654.2 | 654.2 | 0.0 | 357.7 | 475.9 | 9.61 | 7.225 | 7.023–7.500 | 3/3 |
| cpu-budget-recent | 32 → 64 | 767.7 | 767.7 | 0.0 | 306.5 | 414.6 | 10.33 | 6.869 | 6.663–7.270 | 3/3 |
| cpu-budget-long-recent | 32 → 64 | 645.9 | 645.9 | 0.1 | 295.5 | 425.9 | 10.07 | 6.892 | 6.489–7.525 | 3/3 |
| cpu-fifteen | 32 → 64 | 629.6 | 629.6 | 0.1 | 709.8 | 752.5 | 4.70 | 14.043 | 13.902–14.865 | 3/3 |
| cuda | 32 → 64 | 37.9 | 37.9 | 19.4 | 19.6 | 23.0 | 51.46 | 1.262 | 1.260–1.301 | 0/3 |
| cpu-budget | 21 code → 96 | 527.8 | 527.8 | 0.1 | 408.8 | 572.5 | 10.34 | 9.709 | 9.687–10.805 | — |
| cpu-budget-long | 21 code → 96 | 533.7 | 533.7 | 0.0 | 384.3 | 640.8 | 10.46 | 9.619 | 9.594–10.046 | 3/3 |
| cpu-budget-recent | 21 code → 96 | 524.6 | 524.6 | 0.0 | 340.4 | 433.6 | 11.99 | 8.497 | 8.445–9.800 | 3/3 |
| cpu-budget-long-recent | 21 code → 96 | 514.1 | 514.1 | 0.0 | 353.9 | 485.1 | 11.22 | 8.993 | 8.059–9.173 | 3/3 |
| cpu-fifteen | 21 code → 96 | 537.2 | 537.2 | 0.0 | 702.5 | 817.7 | 5.74 | 17.101 | 16.650–17.701 | 3/3 |
| cuda | 21 code → 96 | 31.7 | 31.7 | 19.4 | 19.6 | 22.6 | 51.57 | 1.873 | 1.872–1.879 | 0/3 |
| cpu-budget | 88 copy → 48 | 1537.5 | 1537.5 | 0.0 | 413.2 | 465.9 | 18.65 | 4.058 | 4.053–4.071 | — |
| cpu-budget-long | 88 copy → 48 | 1532.9 | 1532.9 | 0.0 | 662.2 | 722.8 | 22.54 | 3.619 | 3.527–4.324 | 3/3 |
| cpu-budget-recent | 88 copy → 48 | 1470.1 | 1470.1 | 0.0 | 322.4 | 456.5 | 22.62 | 3.548 | 3.443–3.699 | 3/3 |
| cpu-budget-long-recent | 88 copy → 48 | 1611.5 | 1611.5 | 0.0 | 501.2 | 521.3 | 30.57 | 3.197 | 3.039–3.210 | 3/3 |
| cpu-fifteen | 88 copy → 48 | 1499.8 | 1499.8 | 0.0 | 676.4 | 713.1 | 22.71 | 3.564 | 3.554–3.586 | 3/3 |
| cuda | 88 copy → 48 | 50.9 | 50.9 | 19.3 | 19.7 | 22.7 | 51.55 | 0.966 | 0.958–0.981 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu-budget | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-budget | 32 → 64 | 129 | 195 | 66.2% | 3/3 | +0.0% |
| cpu-budget | 21 code → 96 | 204 | 312 | 65.4% | 3/3 | +0.0% |
| cpu-budget | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +0.0% |
| cpu-budget-long | 32 → 64 | 129 | 198 | 65.2% | 3/3 | -0.5% |
| cpu-budget-long | 21 code → 96 | 207 | 329 | 62.9% | 3/3 | +0.9% |
| cpu-budget-long | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +10.8% |
| cpu-budget-recent | 32 → 64 | 122 | 218 | 56.0% | 3/3 | +4.5% |
| cpu-budget-recent | 21 code → 96 | 204 | 346 | 59.0% | 3/3 | +12.5% |
| cpu-budget-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +12.6% |
| cpu-budget-long-recent | 32 → 64 | 122 | 216 | 56.5% | 3/3 | +4.2% |
| cpu-budget-long-recent | 21 code → 96 | 207 | 365 | 56.7% | 3/3 | +7.4% |
| cpu-budget-long-recent | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +21.2% |
| cpu-fifteen | 32 → 64 | 129 | 807 | 16.0% | 3/3 | -95.3% |
| cpu-fifteen | 21 code → 96 | 211 | 1014 | 20.8% | 3/3 | -76.1% |
| cpu-fifteen | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +12.2% |
