# Computing only legal vocabulary rows

For constrained greedy generation the CPU checks possible first characters, then applies the model's full grammar to the remaining token pieces. An ordinary matrix product handles unrestricted positions. The checker independently filters the complete vocabulary and compares every retained dot product bit for bit with the full matrix. The timed runs exclude this extra check. The plain question follows the structured requests in the same process.

All requests start after warm-up with prompt reuse disabled. CPU and Rows alternate order. Times include failed answers. Pass compares parsed JSON values or the normalized city name. Each selected CPU response matched the direct CPU text, finish reason and token counts. TTFT counts the first model output, including hidden tokens. Visible measures the first nonblank text. Rates come from the inference server.

## inkling2

Checked 50 complete grammar masks and 36,059 legal scores across 47 selected steps. Those steps used 0.38% of 9,402,726 rows.

| Task | Engine | Pass | Tokens in → out | TTFT ms | Visible ms | Tokens/s | End s | Paired savings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| code | cpu | 4/4 | 51 → 156 | 718.1 | 8380.1 | 18.66 | 8.909 | — |
| code | rows | 4/4 | 51 → 156 | 732.1 | 8393.1 | 18.67 | 8.923 | 0.07% |
| code | cuda | 4/4 | 51 → 156 | 354.8 | 1473.9 | 126.41 | 1.552 | — |
| long_sort | cpu | 4/4 | 136 → 844 | 1307.6 | 42143.5 | 17.91 | 48.253 | — |
| long_sort | rows | 4/4 | 136 → 844 | 1302.2 | 42120.2 | 17.97 | 48.121 | 0.21% |
| long_sort | cuda | 4/4 | 136 → 964 | 326.8 | 7132.0 | 124.95 | 7.993 | — |
| object | cpu | 4/4 | 40 → 86 | 627.7 | 4113.5 | 18.97 | 5.018 | — |
| object | rows | 4/4 | 40 → 86 | 639.6 | 4103.2 | 19.01 | 5.004 | 0.31% |
| object | cuda | 4/4 | 40 → 86 | 360.1 | 877.6 | 124.35 | 1.010 | — |
| plain | cpu | 4/4 | 27 → 46 | 486.3 | 2668.3 | 18.84 | 2.772 | — |
| plain | rows | 4/4 | 27 → 46 | 493.6 | 2660.8 | 18.84 | 2.764 | 0.73% |
| plain | cuda | 4/4 | 27 → 35 | 333.8 | 572.0 | 119.69 | 0.588 | — |

## qwen38

Checked 47 complete grammar masks and 441 legal scores across 44 selected steps. Those steps used 0.00% of 10,926,080 rows.

| Task | Engine | Pass | Tokens in → out | TTFT ms | Visible ms | Tokens/s | End s | Paired savings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| code | cpu | 4/4 | 48 → 12 | 843.5 | 843.5 | 4.90 | 3.086 | — |
| code | rows | 4/4 | 48 → 12 | 851.6 | 851.6 | 4.97 | 3.074 | 0.52% |
| code | cuda | 4/4 | 48 → 12 | 257.9 | 257.9 | 50.51 | 0.476 | — |
| long_sort | cpu | 4/4 | 165 → 136 | 2572.8 | 2572.8 | 4.84 | 30.474 | — |
| long_sort | rows | 4/4 | 165 → 136 | 2510.6 | 2510.6 | 4.92 | 29.950 | 1.62% |
| long_sort | cuda | 4/4 | 165 → 136 | 400.7 | 400.7 | 51.52 | 3.023 | — |
| object | cpu | 4/4 | 39 → 22 | 730.4 | 730.4 | 4.87 | 5.042 | — |
| object | rows | 4/4 | 39 → 22 | 761.4 | 761.4 | 4.96 | 4.986 | 0.76% |
| object | cuda | 4/4 | 39 → 22 | 343.3 | 343.3 | 51.13 | 0.753 | — |
| plain | cpu | 4/4 | 26 → 2 | 561.1 | 561.1 | 4.89 | 0.765 | — |
| plain | rows | 4/4 | 26 → 2 | 551.7 | 551.7 | 4.93 | 0.754 | 1.17% |
| plain | cuda | 4/4 | 26 → 2 | 57.9 | 57.9 | 32.50 | 0.092 | — |

## qwen4

Checked 46 complete grammar masks and 430 legal scores across 43 selected steps. Those steps used 0.00% of 10,677,760 rows.

| Task | Engine | Pass | Tokens in → out | TTFT ms | Visible ms | Tokens/s | End s | Paired savings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| code | cpu | 0/4 | 59 → 8 | 424.6 | 424.6 | 21.14 | 0.756 | — |
| code | rows | 0/4 | 59 → 8 | 418.0 | 418.0 | 22.40 | 0.729 | 4.86% |
| code | cuda | 4/4 | 59 → 12 | 97.4 | 97.4 | 81.85 | 0.256 | — |
| long_sort | cpu | 4/4 | 176 → 136 | 963.2 | 963.2 | 21.25 | 7.301 | — |
| long_sort | rows | 4/4 | 176 → 136 | 967.9 | 967.9 | 22.07 | 7.117 | 3.18% |
| long_sort | cuda | 4/4 | 176 → 136 | 337.4 | 337.4 | 144.47 | 1.269 | — |
| object | cpu | 4/4 | 50 → 16 | 379.6 | 379.6 | 21.25 | 1.081 | — |
| object | rows | 4/4 | 50 → 16 | 373.8 | 373.8 | 22.87 | 1.029 | 5.44% |
| object | cuda | 4/4 | 50 → 16 | 110.0 | 110.0 | 65.73 | 0.339 | — |
| plain | cpu | 4/4 | 37 → 2 | 267.6 | 267.6 | 21.69 | 0.314 | — |
| plain | rows | 4/4 | 37 → 2 | 267.7 | 267.7 | 21.29 | 0.315 | -0.12% |
| plain | cuda | 4/4 | 37 → 2 | 46.1 | 46.1 | 61.37 | 0.063 | — |
