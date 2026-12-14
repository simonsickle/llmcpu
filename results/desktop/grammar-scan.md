# Computing only legal vocabulary rows

For constrained greedy generation the CPU checks possible first characters, then applies the model's full grammar to the remaining token pieces. An ordinary matrix product handles unrestricted positions. The checker independently filters the complete vocabulary and compares every retained dot product bit for bit with the full matrix. The timed runs exclude this extra check. The plain question follows the structured requests in the same process.

All requests start after warm-up with prompt reuse disabled. The timed CPU engines rotate order. Times include failed answers. Pass compares parsed JSON values or the normalized city name. Each selected CPU response matched the direct CPU text, finish reason and token counts. TTFT counts the first model output, including hidden tokens. Visible measures the first nonblank text. Rates come from the inference server.

## qwen4

Checked 70 complete grammar masks and 408 legal scores across 67 selected steps. Those steps used 0.00% of 16,637,440 rows. The AVX2 scan proved a legal winner on 151 of 154 shadow steps. Each such ID matched the final stock sampler choice, including grammar rejections. The remaining steps used the original chain. All measured CPU output IDs matched.

| Task | Engine | Pass | Tokens in → out | TTFT ms | Visible ms | Tokens/s | End s | Paired savings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| object | cpu | 4/4 | 50 → 16 | 381.1 | 381.1 | 20.49 | 1.105 | — |
| object | rows | 4/4 | 50 → 16 | 395.8 | 395.8 | 22.79 | 1.054 | 6.64% |
| object | scan | 4/4 | 50 → 16 | 352.7 | 352.7 | 21.67 | 1.045 | 7.15% |
| object | rows-scan | 4/4 | 50 → 16 | 337.1 | 337.1 | 21.79 | 1.027 | 8.27% |
| object | cuda | 4/4 | 50 → 16 | 324.2 | 324.2 | 126.50 | 0.443 | — |
| readings | cpu | 4/4 | 86 → 59 | 555.2 | 555.2 | 21.31 | 3.270 | — |
| readings | rows | 4/4 | 86 → 59 | 602.8 | 602.8 | 22.58 | 3.172 | 5.76% |
| readings | scan | 4/4 | 86 → 59 | 552.9 | 552.9 | 21.68 | 3.225 | 1.38% |
| readings | rows-scan | 4/4 | 86 → 59 | 568.0 | 568.0 | 23.28 | 3.056 | 7.03% |
| readings | cuda | 4/4 | 86 → 59 | 323.1 | 323.1 | 145.17 | 0.723 | — |
| order | cpu | 4/4 | 83 → 79 | 524.9 | 524.9 | 21.55 | 4.141 | — |
| order | rows | 4/4 | 83 → 79 | 550.6 | 550.6 | 22.21 | 4.062 | 3.13% |
| order | scan | 4/4 | 83 → 79 | 540.8 | 540.8 | 21.35 | 4.199 | -0.28% |
| order | rows-scan | 4/4 | 83 → 79 | 541.4 | 541.4 | 22.55 | 3.998 | 4.60% |
| order | cuda | 4/4 | 83 → 79 | 288.7 | 288.7 | 146.99 | 0.823 | — |
| plain | cpu | 4/4 | 37 → 2 | 266.9 | 266.9 | 21.68 | 0.313 | — |
| plain | rows | 4/4 | 37 → 2 | 278.5 | 278.5 | 21.48 | 0.325 | -4.44% |
| plain | scan | 4/4 | 37 → 2 | 263.9 | 263.9 | 21.58 | 0.312 | 0.67% |
| plain | rows-scan | 4/4 | 37 → 2 | 279.2 | 279.2 | 21.46 | 0.328 | -4.10% |
| plain | cuda | 4/4 | 37 → 2 | 62.8 | 62.8 | 42.49 | 0.086 | — |

## inkling2

Checked 76 complete grammar masks and 13,747 legal scores across 70 selected steps. Those steps used 0.10% of 14,004,060 rows. Starts in Inkling's visible answer block. The AVX2 scan proved a legal winner on 164 of 164 shadow steps. Each such ID matched the final stock sampler choice, including grammar rejections. The remaining steps used the original chain. All measured CPU output IDs matched.

| Task | Engine | Pass | Tokens in → out | TTFT ms | Visible ms | Tokens/s | End s | Paired savings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| object | cpu | 4/4 | 42 → 18 | 524.3 | 524.3 | 18.92 | 1.417 | — |
| object | rows | 4/4 | 42 → 18 | 555.8 | 555.8 | 19.35 | 1.420 | 0.06% |
| object | scan | 4/4 | 42 → 18 | 547.1 | 547.1 | 18.52 | 1.475 | -1.17% |
| object | rows-scan | 4/4 | 42 → 18 | 572.5 | 572.5 | 19.64 | 1.441 | 2.03% |
| object | cuda | 4/4 | 42 → 18 | 301.1 | 301.1 | 112.76 | 0.456 | — |
| readings | cpu | 4/4 | 74 → 60 | 810.5 | 810.5 | 18.98 | 3.931 | — |
| readings | rows | 4/4 | 74 → 60 | 806.1 | 806.1 | 19.59 | 3.824 | 3.44% |
| readings | scan | 4/4 | 74 → 60 | 836.7 | 836.7 | 18.72 | 3.980 | -1.43% |
| readings | rows-scan | 4/4 | 74 → 60 | 799.5 | 799.5 | 19.40 | 3.835 | 2.28% |
| readings | cuda | 4/4 | 74 → 60 | 344.6 | 344.6 | 123.67 | 0.823 | — |
| order | cpu | 4/4 | 72 → 86 | 796.7 | 796.7 | 18.81 | 5.311 | — |
| order | rows | 4/4 | 72 → 86 | 781.3 | 781.3 | 19.35 | 5.179 | 2.31% |
| order | scan | 4/4 | 72 → 86 | 793.8 | 793.8 | 18.84 | 5.311 | 0.00% |
| order | rows-scan | 4/4 | 72 → 86 | 790.1 | 790.1 | 19.32 | 5.193 | 2.33% |
| order | cuda | 4/4 | 72 → 86 | 271.6 | 271.6 | 125.30 | 0.947 | — |
| plain | cpu | 4/4 | 30 → 3 | 442.7 | 442.7 | 18.07 | 0.552 | — |
| plain | rows | 4/4 | 30 → 3 | 405.4 | 405.4 | 17.70 | 0.516 | 4.31% |
| plain | scan | 4/4 | 30 → 3 | 426.7 | 426.7 | 18.20 | 0.537 | 0.05% |
| plain | rows-scan | 4/4 | 30 → 3 | 409.9 | 409.9 | 18.82 | 0.517 | 6.39% |
| plain | cuda | 4/4 | 30 → 3 | 160.1 | 160.1 | 38.38 | 0.215 | — |

## qwen38

Checked 70 complete grammar masks and 408 legal scores across 67 selected steps. Those steps used 0.00% of 16,637,440 rows. The AVX2 scan proved a legal winner on 160 of 160 shadow steps. Each such ID matched the final stock sampler choice, including grammar rejections. The remaining steps used the original chain. All measured CPU output IDs matched.

| Task | Engine | Pass | Tokens in → out | TTFT ms | Visible ms | Tokens/s | End s | Paired savings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| object | cpu | 2/2 | 39 → 22 | 842.5 | 842.5 | 4.92 | 5.109 | — |
| object | rows | 2/2 | 39 → 22 | 855.0 | 855.0 | 4.99 | 5.068 | 0.80% |
| object | scan | 2/2 | 39 → 22 | 1097.8 | 1097.8 | 4.90 | 5.383 | -5.29% |
| object | rows-scan | 2/2 | 39 → 22 | 793.5 | 793.5 | 5.00 | 4.994 | 2.19% |
| object | cuda | 2/2 | 39 → 22 | 386.4 | 386.4 | 50.88 | 0.799 | — |
| readings | cpu | 2/2 | 75 → 59 | 1312.9 | 1312.9 | 4.89 | 13.163 | — |
| readings | rows | 2/2 | 75 → 59 | 1831.5 | 1831.5 | 5.04 | 13.342 | -1.35% |
| readings | scan | 2/2 | 75 → 59 | 1307.7 | 1307.7 | 4.91 | 13.124 | 0.30% |
| readings | rows-scan | 2/2 | 75 → 59 | 1295.5 | 1295.5 | 5.06 | 12.752 | 3.13% |
| readings | cuda | 2/2 | 75 → 59 | 333.7 | 333.7 | 51.49 | 1.460 | — |
| order | cpu | 2/2 | 72 → 79 | 1438.1 | 1438.1 | 4.91 | 17.328 | — |
| order | rows | 2/2 | 72 → 79 | 1449.1 | 1449.1 | 5.01 | 17.013 | 1.81% |
| order | scan | 2/2 | 72 → 79 | 1392.1 | 1392.1 | 4.92 | 17.256 | 0.42% |
| order | rows-scan | 2/2 | 72 → 79 | 1299.7 | 1299.7 | 5.01 | 16.867 | 2.66% |
| order | cuda | 2/2 | 72 → 79 | 280.8 | 280.8 | 51.51 | 1.795 | — |
| plain | cpu | 2/2 | 26 → 2 | 537.8 | 537.8 | 5.00 | 0.738 | — |
| plain | rows | 2/2 | 26 → 2 | 550.1 | 550.1 | 4.91 | 0.754 | -2.11% |
| plain | scan | 2/2 | 26 → 2 | 562.7 | 562.7 | 4.97 | 0.764 | -3.54% |
| plain | rows-scan | 2/2 | 26 → 2 | 547.2 | 547.2 | 4.97 | 0.749 | -1.44% |
| plain | cuda | 2/2 | 26 → 2 | 185.9 | 185.9 | 30.54 | 0.225 | — |
