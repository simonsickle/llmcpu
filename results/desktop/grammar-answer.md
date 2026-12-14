# Computing only legal vocabulary rows

For constrained greedy generation the CPU checks possible first characters, then applies the model's full grammar to the remaining token pieces. An ordinary matrix product handles unrestricted positions. The checker independently filters the complete vocabulary and compares every retained dot product bit for bit with the full matrix. The timed runs exclude this extra check. The plain question follows the structured requests in the same process.

All requests start after warm-up with prompt reuse disabled. CPU and Rows alternate order. Times include failed answers. Pass compares parsed JSON values or the normalized city name. Each selected CPU response matched the direct CPU text, finish reason and token counts. TTFT counts the first model output, including hidden tokens. Visible measures the first nonblank text. Rates come from the inference server.

## inkling2

Checked 53 complete grammar masks and 36,059 legal scores across 47 selected steps. Those steps used 0.38% of 9,402,726 rows. Starts in Inkling's visible answer block.

| Task | Engine | Pass | Tokens in → out | TTFT ms | Visible ms | Tokens/s | End s | Paired savings |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| code | cpu | 4/4 | 53 → 11 | 636.2 | 636.2 | 19.19 | 1.155 | — |
| code | rows | 4/4 | 53 → 11 | 635.9 | 635.9 | 19.57 | 1.147 | -0.31% |
| code | cuda | 4/4 | 53 → 11 | 161.6 | 161.6 | 72.31 | 0.324 | — |
| long_sort | cpu | 4/4 | 138 → 107 | 1208.8 | 1208.8 | 18.51 | 6.962 | — |
| long_sort | rows | 4/4 | 138 → 107 | 1192.3 | 1192.3 | 19.10 | 6.741 | 2.72% |
| long_sort | cuda | 4/4 | 138 → 107 | 308.0 | 308.0 | 125.42 | 1.155 | — |
| object | cpu | 4/4 | 42 → 18 | 549.6 | 549.6 | 18.90 | 1.462 | — |
| object | rows | 4/4 | 42 → 18 | 535.7 | 535.7 | 19.55 | 1.432 | 2.15% |
| object | cuda | 4/4 | 42 → 18 | 164.3 | 164.3 | 83.90 | 0.386 | — |
| plain | cpu | 4/4 | 30 → 3 | 419.4 | 419.4 | 18.41 | 0.528 | — |
| plain | rows | 4/4 | 30 → 3 | 415.3 | 415.3 | 17.52 | 0.524 | 0.79% |
| plain | cuda | 4/4 | 30 → 3 | 75.0 | 75.0 | 50.57 | 0.117 | — |
