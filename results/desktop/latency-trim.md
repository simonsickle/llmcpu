# Local inference latency

The main measure is elapsed time from sending the request until the stream finishes. Lower values are better. Each fixed-length trial sends text to the tokenizer, uses greedy decoding with EOS ignored, and processes its entire prompt afresh. The optional copy row repeats text from the request. The edit task asks for a variable rename. The series task asks for more numbered Python functions.

TTFT measures the first token ID received. Visible measures the first non-whitespace text. Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. Each number is the median of the per-request measurements. Decode rate excludes prompt work.

Each fresh server first answers “What is the capital of France? Reply with the city name only.” through the chat template, stopping naturally. Launch times include model loading. The server skips its dummy warm-up on all engines. File caches remain under OS control. One-time setup and weight preparation are separate.

Trim compares all prefixes after generating an MTP draft. Every option pays the time already spent drafting. The main model only checks the retained prefix, which may be empty. Reported proposal counts cover tokens sent to verification.

Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. Budget chooses when to stop within that cap from this request’s costs and observed matches. Recent limits only the draft vocabulary. The main model checks every proposal. The code task completes a Python merge function without an input implementation. See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).

Fifteen allows up to 15 sequential Qwen proposals. Budget-long can stop before that cap. The draft must earn back every extra step through accepted target tokens.

## qwen4

GGUF `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.627 | 1.210 | 1.210 | 1.266 | Paris |
| cpu-recent | 0.744 | 1.865 | 1.865 | 2.021 | Paris |
| cpu-budget-recent | 0.726 | 1.734 | 1.734 | 1.894 | Paris |
| cpu-trim-recent | 0.755 | 1.557 | 1.557 | 1.716 | Paris |
| cpu-budget-long-recent | 0.743 | 2.059 | 2.059 | 2.217 | Paris |
| cpu-trim-long-recent | 0.722 | 1.530 | 1.530 | 1.694 | Paris |
| cuda | 9.017 | 9.173 | 9.173 | 9.193 | Paris |

| Tokens in → out | cpu end s | cpu-recent end s | cpu-budget-recent end s | cpu-trim-recent end s | cpu-budget-long-recent end s | cpu-trim-long-recent end s | cuda end s | cpu / cpu-recent | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 3.294 | 2.362 | 2.326 | 2.292 | 2.307 | 2.264 | 0.452 | 1.39× | 7.29× | 3/3 |
| 256 → 64 | 4.306 | 4.033 | 3.700 | 3.715 | 3.719 | 3.709 | 0.485 | 1.07× | 8.89× | 3/3 |
| 21 code → 96 | 4.655 | 2.594 | 2.322 | 2.371 | 2.292 | 2.329 | 0.679 | 1.79× | 6.85× | 3/3 |
| 88 copy → 48 | 2.712 | 1.572 | 1.342 | 1.328 | 1.254 | 1.215 | 0.361 | 1.73× | 7.51× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-recent trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 279.9 | 279.9 | 45.5 | 58.4 | 77.7 | 20.57 | 3.294 | 3.222–3.621 | — |
| cpu-recent | 32 → 64 | 250.1 | 250.1 | 0.0 | 84.5 | 112.0 | 29.84 | 2.362 | 2.311–2.842 | 3/3 |
| cpu-budget-recent | 32 → 64 | 262.7 | 262.7 | 0.0 | 93.6 | 123.5 | 30.24 | 2.326 | 2.230–2.812 | 3/3 |
| cpu-trim-recent | 32 → 64 | 262.5 | 262.5 | 0.0 | 88.3 | 118.4 | 30.91 | 2.292 | 2.263–2.684 | 3/3 |
| cpu-budget-long-recent | 32 → 64 | 262.6 | 262.6 | 0.0 | 89.3 | 134.8 | 30.73 | 2.307 | 2.234–2.696 | 3/3 |
| cpu-trim-long-recent | 32 → 64 | 260.5 | 260.5 | 0.0 | 89.9 | 102.1 | 31.31 | 2.264 | 2.261–2.702 | 3/3 |
| cuda | 32 → 64 | 27.7 | 27.7 | 6.6 | 6.9 | 13.8 | 148.61 | 0.452 | 0.451–0.549 | 0/3 |
| cpu | 256 → 64 | 1359.7 | 1359.7 | 46.2 | 52.7 | 54.4 | 21.00 | 4.306 | 4.274–4.592 | — |
| cpu-recent | 256 → 64 | 1478.1 | 1478.1 | 0.0 | 87.4 | 110.4 | 24.66 | 4.033 | 3.805–4.257 | 3/3 |
| cpu-budget-recent | 256 → 64 | 1243.4 | 1243.4 | 59.3 | 93.7 | 115.1 | 25.65 | 3.700 | 3.569–4.109 | 3/3 |
| cpu-trim-recent | 256 → 64 | 1257.5 | 1257.5 | 51.4 | 96.3 | 120.8 | 25.67 | 3.715 | 3.590–4.241 | 3/3 |
| cpu-budget-long-recent | 256 → 64 | 1251.4 | 1251.4 | 59.5 | 101.1 | 116.3 | 25.53 | 3.719 | 3.637–4.047 | 3/3 |
| cpu-trim-long-recent | 256 → 64 | 1246.1 | 1246.1 | 51.6 | 95.6 | 166.7 | 25.59 | 3.709 | 3.628–4.153 | 3/3 |
| cuda | 256 → 64 | 48.3 | 48.3 | 6.7 | 7.0 | 18.5 | 144.34 | 0.485 | 0.481–0.493 | 0/3 |
| cpu | 21 code → 96 | 192.7 | 192.7 | 45.3 | 52.0 | 80.8 | 21.29 | 4.655 | 4.540–4.873 | — |
| cpu-recent | 21 code → 96 | 198.8 | 198.8 | 0.0 | 84.0 | 159.2 | 39.66 | 2.594 | 2.540–2.840 | 3/3 |
| cpu-budget-recent | 21 code → 96 | 212.5 | 212.5 | 0.0 | 116.1 | 160.3 | 44.47 | 2.322 | 2.306–2.503 | 3/3 |
| cpu-trim-recent | 21 code → 96 | 201.6 | 201.6 | 0.0 | 114.9 | 140.2 | 43.74 | 2.371 | 2.327–2.451 | 3/3 |
| cpu-budget-long-recent | 21 code → 96 | 222.4 | 222.4 | 0.0 | 108.6 | 157.0 | 45.70 | 2.292 | 2.258–2.393 | 3/3 |
| cpu-trim-long-recent | 21 code → 96 | 222.1 | 222.1 | 0.0 | 115.1 | 164.9 | 45.44 | 2.329 | 2.266–2.362 | 3/3 |
| cuda | 21 code → 96 | 31.2 | 31.2 | 6.7 | 6.9 | 15.3 | 147.05 | 0.679 | 0.669–0.682 | 0/3 |
| cpu | 88 copy → 48 | 538.9 | 538.9 | 44.9 | 50.4 | 57.6 | 21.63 | 2.712 | 2.710–2.718 | — |
| cpu-recent | 88 copy → 48 | 545.3 | 545.3 | 0.0 | 91.4 | 132.5 | 45.77 | 1.572 | 1.547–1.641 | 3/3 |
| cpu-budget-recent | 88 copy → 48 | 561.8 | 561.8 | 0.0 | 119.8 | 185.4 | 60.30 | 1.342 | 1.251–1.377 | 3/3 |
| cpu-trim-recent | 88 copy → 48 | 592.5 | 592.5 | 0.0 | 118.8 | 124.6 | 65.88 | 1.328 | 1.294–1.406 | 3/3 |
| cpu-budget-long-recent | 88 copy → 48 | 543.5 | 543.5 | 0.0 | 152.0 | 186.3 | 66.20 | 1.254 | 1.242–1.297 | 3/3 |
| cpu-trim-long-recent | 88 copy → 48 | 552.2 | 552.2 | 0.0 | 131.5 | 186.4 | 70.92 | 1.215 | 1.191–1.324 | 3/3 |
| cuda | 88 copy → 48 | 34.3 | 34.3 | 6.7 | 6.9 | 19.5 | 143.83 | 0.361 | 0.359–0.361 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-recent | 32 → 64 | 111 | 225 | 49.3% | 3/3 | +28.3% |
| cpu-recent | 256 → 64 | 96 | 276 | 34.8% | 3/3 | +6.3% |
| cpu-recent | 21 code → 96 | 198 | 261 | 75.9% | 3/3 | +44.3% |
| cpu-recent | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +42.0% |
| cpu-budget-recent | 32 → 64 | 110 | 186 | 59.1% | 3/3 | +29.4% |
| cpu-budget-recent | 256 → 64 | 93 | 192 | 48.4% | 3/3 | +14.1% |
| cpu-budget-recent | 21 code → 96 | 218 | 261 | 83.5% | 3/3 | +50.1% |
| cpu-budget-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +50.5% |
| cpu-trim-recent | 32 → 64 | 108 | 171 | 63.2% | 3/3 | +30.4% |
| cpu-trim-recent | 256 → 64 | 90 | 165 | 54.5% | 3/3 | +13.7% |
| cpu-trim-recent | 21 code → 96 | 214 | 245 | 87.3% | 3/3 | +49.1% |
| cpu-trim-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +51.0% |
| cpu-budget-long-recent | 32 → 64 | 111 | 183 | 60.7% | 3/3 | +29.9% |
| cpu-budget-long-recent | 256 → 64 | 93 | 192 | 48.4% | 3/3 | +13.6% |
| cpu-budget-long-recent | 21 code → 96 | 219 | 270 | 81.1% | 3/3 | +50.8% |
| cpu-budget-long-recent | 88 copy → 48 | 126 | 129 | 97.7% | 3/3 | +53.8% |
| cpu-trim-long-recent | 32 → 64 | 108 | 171 | 63.2% | 3/3 | +31.3% |
| cpu-trim-long-recent | 256 → 64 | 90 | 165 | 54.5% | 3/3 | +13.9% |
| cpu-trim-long-recent | 21 code → 96 | 218 | 246 | 88.6% | 3/3 | +50.0% |
| cpu-trim-long-recent | 88 copy → 48 | 126 | 129 | 97.7% | 3/3 | +55.2% |

## qwen38

GGUF `Qwen3.8-27B-Q4_K_M.gguf`, context window of 4,096 tokens.

All engines disable reusable prompt checkpoints and the server's RAM prompt cache.

| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |
|---|---:|---:|---:|---:|---|
| cpu | 0.311 | 2.200 | 2.200 | 2.401 | Paris |
| cpu-recent | 0.480 | 2.589 | 2.589 | 2.859 | Paris |
| cpu-budget-recent | 0.445 | 2.372 | 2.372 | 2.715 | Paris |
| cpu-trim-recent | 0.413 | 2.303 | 2.303 | 2.631 | Paris |
| cpu-budget-long-recent | 0.423 | 2.939 | 2.939 | 3.504 | Paris |
| cpu-trim-long-recent | 0.432 | 2.442 | 2.442 | 2.765 | Paris |
| cuda | 5.523 | 5.573 | 5.573 | 5.599 | Paris |

| Tokens in → out | cpu end s | cpu-recent end s | cpu-budget-recent end s | cpu-trim-recent end s | cpu-budget-long-recent end s | cpu-trim-long-recent end s | cuda end s | cpu / cpu-recent | cpu / cuda | Same IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 64 | 13.731 | 6.809 | 6.509 | 6.838 | 6.335 | 6.479 | 1.257 | 2.02× | 10.92× | 3/3 |
| 256 → 64 | 16.828 | 11.001 | 11.529 | 11.613 | 11.160 | 11.039 | 1.323 | 1.53× | 12.72× | 3/3 |
| 21 code → 96 | 19.942 | 8.508 | 8.538 | 8.187 | 8.136 | 8.042 | 1.872 | 2.34× | 10.65× | 3/3 |
| 88 copy → 48 | 11.128 | 4.792 | 3.467 | 3.527 | 3.099 | 3.086 | 0.973 | 2.32× | 11.44× | 3/3 |

Gap max is the median of the longest pauses between token IDs in each request. A few long verification passes can be invisible at the 95th percentile. An em dash marks one-token answers or measurements without this field.

Ratios divide the first named engine's elapsed time by the second's. Same IDs counts paired cpu and cpu-recent trials with matching hashes of the entire output token sequence. Other backends can differ in floating-point rounding.

| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Gap max ms | Decode tokens/s | End s | Min–max s | IDs matching cpu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 32 → 64 | 644.1 | 644.1 | 203.7 | 219.7 | 223.7 | 4.88 | 13.731 | 13.479–13.736 | — |
| cpu-recent | 32 → 64 | 642.3 | 642.3 | 0.1 | 278.7 | 328.8 | 10.17 | 6.809 | 6.535–7.277 | 3/3 |
| cpu-budget-recent | 32 → 64 | 739.4 | 739.4 | 0.0 | 282.4 | 368.4 | 10.99 | 6.509 | 6.368–6.951 | 3/3 |
| cpu-trim-recent | 32 → 64 | 647.7 | 647.7 | 0.0 | 286.1 | 552.2 | 10.20 | 6.838 | 6.586–7.187 | 3/3 |
| cpu-budget-long-recent | 32 → 64 | 652.4 | 652.4 | 0.0 | 281.1 | 377.0 | 11.05 | 6.335 | 6.320–6.603 | 3/3 |
| cpu-trim-long-recent | 32 → 64 | 660.8 | 660.8 | 0.0 | 280.7 | 342.7 | 10.81 | 6.479 | 6.444–6.744 | 3/3 |
| cuda | 32 → 64 | 36.8 | 36.8 | 19.3 | 19.5 | 23.1 | 51.64 | 1.257 | 1.257–1.260 | 0/3 |
| cpu | 256 → 64 | 3883.0 | 3883.0 | 203.8 | 217.9 | 222.6 | 4.87 | 16.828 | 16.813–16.852 | — |
| cpu-recent | 256 → 64 | 4015.5 | 4015.5 | 0.1 | 282.0 | 445.6 | 9.02 | 11.001 | 10.900–11.901 | 3/3 |
| cpu-budget-recent | 256 → 64 | 4046.6 | 4046.6 | 0.1 | 322.5 | 405.5 | 8.42 | 11.529 | 10.961–12.028 | 3/3 |
| cpu-trim-recent | 256 → 64 | 4042.3 | 4042.3 | 0.1 | 299.6 | 427.3 | 8.62 | 11.613 | 11.168–11.634 | 3/3 |
| cpu-budget-long-recent | 256 → 64 | 3881.3 | 3881.3 | 0.1 | 289.5 | 416.8 | 8.74 | 11.160 | 11.066–11.644 | 3/3 |
| cpu-trim-long-recent | 256 → 64 | 3878.0 | 3878.0 | 0.1 | 285.9 | 351.9 | 8.83 | 11.039 | 11.010–11.398 | 3/3 |
| cuda | 256 → 64 | 101.5 | 101.5 | 19.3 | 19.6 | 22.9 | 51.58 | 1.323 | 1.310–1.327 | 0/3 |
| cpu | 21 code → 96 | 522.0 | 522.0 | 201.8 | 216.9 | 220.9 | 4.92 | 19.942 | 19.791–19.944 | — |
| cpu-recent | 21 code → 96 | 522.8 | 522.8 | 0.0 | 255.7 | 288.7 | 12.14 | 8.508 | 8.329–8.991 | 3/3 |
| cpu-budget-recent | 21 code → 96 | 512.4 | 512.4 | 0.0 | 327.2 | 535.3 | 12.12 | 8.538 | 8.055–9.289 | 3/3 |
| cpu-trim-recent | 21 code → 96 | 507.0 | 507.0 | 0.0 | 319.6 | 396.8 | 12.36 | 8.187 | 8.133–8.581 | 3/3 |
| cpu-budget-long-recent | 21 code → 96 | 516.1 | 516.1 | 0.0 | 325.3 | 439.1 | 12.47 | 8.136 | 7.936–8.698 | 3/3 |
| cpu-trim-long-recent | 21 code → 96 | 523.3 | 523.3 | 0.0 | 332.3 | 450.2 | 12.64 | 8.042 | 7.990–8.800 | 3/3 |
| cuda | 21 code → 96 | 34.2 | 34.2 | 19.3 | 19.6 | 22.8 | 51.64 | 1.872 | 1.870–1.881 | 0/3 |
| cpu | 88 copy → 48 | 1563.3 | 1563.3 | 202.7 | 218.1 | 220.2 | 4.91 | 11.128 | 11.010–11.253 | — |
| cpu-recent | 88 copy → 48 | 1519.6 | 1519.6 | 0.0 | 268.1 | 450.2 | 14.36 | 4.792 | 4.488–4.958 | 3/3 |
| cpu-budget-recent | 88 copy → 48 | 1500.6 | 1500.6 | 0.0 | 332.4 | 340.0 | 24.10 | 3.467 | 3.443–3.591 | 3/3 |
| cpu-trim-recent | 88 copy → 48 | 1505.2 | 1505.2 | 0.0 | 330.8 | 351.5 | 23.81 | 3.527 | 3.469–3.606 | 3/3 |
| cpu-budget-long-recent | 88 copy → 48 | 1514.4 | 1514.4 | 0.0 | 508.8 | 536.4 | 29.77 | 3.099 | 3.058–3.108 | 3/3 |
| cpu-trim-long-recent | 88 copy → 48 | 1525.7 | 1525.7 | 0.0 | 499.8 | 535.5 | 30.23 | 3.086 | 3.057–3.106 | 3/3 |
| cuda | 88 copy → 48 | 59.5 | 59.5 | 19.3 | 19.7 | 22.8 | 51.45 | 0.973 | 0.960–0.977 | 3/3 |

| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as cpu | Time saved |
|---|---|---:|---:|---:|---:|---:|
| cpu-recent | 32 → 64 | 117 | 210 | 55.7% | 3/3 | +50.4% |
| cpu-recent | 256 → 64 | 108 | 240 | 45.0% | 3/3 | +34.6% |
| cpu-recent | 21 code → 96 | 189 | 279 | 67.7% | 3/3 | +57.3% |
| cpu-recent | 88 copy → 48 | 105 | 105 | 100.0% | 3/3 | +56.9% |
| cpu-budget-recent | 32 → 64 | 123 | 210 | 58.6% | 3/3 | +52.6% |
| cpu-budget-recent | 256 → 64 | 108 | 249 | 43.4% | 3/3 | +31.5% |
| cpu-budget-recent | 21 code → 96 | 204 | 347 | 58.8% | 3/3 | +57.2% |
| cpu-budget-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +68.8% |
| cpu-trim-recent | 32 → 64 | 123 | 207 | 59.4% | 3/3 | +50.2% |
| cpu-trim-recent | 256 → 64 | 108 | 240 | 45.0% | 3/3 | +31.0% |
| cpu-trim-recent | 21 code → 96 | 204 | 330 | 61.8% | 3/3 | +58.9% |
| cpu-trim-recent | 88 copy → 48 | 123 | 123 | 100.0% | 3/3 | +68.3% |
| cpu-budget-long-recent | 32 → 64 | 123 | 213 | 57.7% | 3/3 | +53.9% |
| cpu-budget-long-recent | 256 → 64 | 108 | 252 | 42.9% | 3/3 | +33.7% |
| cpu-budget-long-recent | 21 code → 96 | 207 | 360 | 57.5% | 3/3 | +59.2% |
| cpu-budget-long-recent | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +72.2% |
| cpu-trim-long-recent | 32 → 64 | 123 | 207 | 59.4% | 3/3 | +52.8% |
| cpu-trim-long-recent | 256 → 64 | 108 | 240 | 45.0% | 3/3 | +34.4% |
| cpu-trim-long-recent | 21 code → 96 | 207 | 351 | 59.0% | 3/3 | +59.7% |
| cpu-trim-long-recent | 88 copy → 48 | 132 | 132 | 100.0% | 3/3 | +72.3% |
