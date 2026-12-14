# Draft vocabulary search using recent target scores

This exploratory run compared four methods in sequence. A low-priority native build overlapped part of the Qwen3.8 timing sweep. Use the score checks and output hashes for correctness. The wall times are provisional, particularly for that model. The [Qwen3.8 repeat](projection-recent-clean.md) measures the four methods again without a concurrent native build.

Recent includes low-ID and control tokens, the last 2,048 context tokens, and high scores from up to 16 target steps in this request. A 4 KiB array stores 1,024 approximate winners per step. It keeps the top 192 and rounds repacked Q4_0 rows to tiles of eight. Only the draft uses this list. [NanoSpec](https://arxiv.org/abs/2605.26444) motivated testing a context-dependent vocabulary.

Each draft starts from the same quantized prediction head. The experiment fits a basis to the local head weights without prompts or training. A small projection estimates all remaining vocabulary scores after reserving a common prefix and the last 512 entries. The CPU scores selected rows again with the original weights. The target always checks the proposal against its complete vocabulary.

The shadow test computes both versions on the same hidden vector and returns the original full draft scores. Coverage measures how often the candidate set includes the full head’s unique winner. Reserved counts wins by the always included IDs. Fixed counts wins that a static list with the first 32,768 and last 512 IDs would have captured on the same steps. Beyond fixed counts successful search results outside that list. The last column checks bitwise equality of all retained FP32 scores.

| Model | Rank | Rows per step | Reserved | Fixed | Beyond fixed | Included / steps | Coverage | Different scores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen4 | Recent | 17765 | 289 | 431 | 161 | 580/631 | 91.9% | 0/11209480 |
| qwen38 | Recent | 6643 | 279 | 390 | 136 | 514/550 | 93.5% | 0/3653434 |

Timing runs disable the shadow comparison and use a fresh, uncached prompt each time. Times are medians in seconds. Speedup and ID agreement use the full MTP draft as reference. An exact retained score does not imply that the shortlist contains every winner.

| Model | Head | Input → output | TTFT | End | Speedup | Accepted | Same output IDs |
|---|---|---|---:|---:|---:|---:|---:|
| qwen4 | full | 32 → 64 | 0.268 | 2.601 | 1.00× | 111/225 | 3/3 |
| qwen4 | full | copy → 64 | 0.580 | 2.043 | 1.00× | 141/141 | 3/3 |
| qwen4 | full | zh → 64 | 0.204 | 3.030 | 1.00× | 96/273 | 3/3 |
| qwen4 | full | code → 64 | 0.188 | 2.193 | 1.00× | 126/186 | 3/3 |
| qwen4 | recent | 32 → 64 | 0.285 | 2.510 | 1.04× | 111/225 | 3/3 |
| qwen4 | recent | copy → 64 | 0.607 | 2.024 | 1.01× | 141/141 | 3/3 |
| qwen4 | recent | zh → 64 | 0.194 | 2.814 | 1.08× | 93/282 | 3/3 |
| qwen4 | recent | code → 64 | 0.202 | 1.983 | 1.11× | 126/186 | 3/3 |
| qwen4 | fixed 33,280 | 32 → 64 | 0.262 | 2.553 | 1.02× | 105/243 | 3/3 |
| qwen4 | fixed 33,280 | copy → 64 | 0.585 | 2.108 | 0.97× | 135/147 | 3/3 |
| qwen4 | fixed 33,280 | zh → 64 | 0.201 | 4.166 | 0.73× | 48/414 | 3/3 |
| qwen4 | fixed 33,280 | code → 64 | 0.195 | 1.905 | 1.15× | 126/186 | 3/3 |
| qwen4 | rank 256 | 32 → 64 | 0.280 | 2.491 | 1.04× | 111/225 | 3/3 |
| qwen4 | rank 256 | copy → 64 | 0.552 | 2.040 | 1.00× | 141/141 | 3/3 |
| qwen4 | rank 256 | zh → 64 | 0.216 | 3.304 | 0.92× | 84/309 | 3/3 |
| qwen4 | rank 256 | code → 64 | 0.230 | 2.000 | 1.10× | 126/186 | 3/3 |
| qwen38 | full | 32 → 64 | 0.655 | 8.095 | 1.00× | 120/204 | 3/3 |
| qwen38 | full | copy → 64 | 1.496 | 6.499 | 1.00× | 141/141 | 3/3 |
| qwen38 | full | zh → 64 | 0.497 | 7.820 | 1.00× | 114/216 | 3/3 |
| qwen38 | full | code → 64 | 0.498 | 6.324 | 1.00× | 128/177 | 3/3 |
| qwen38 | recent | 32 → 64 | 0.668 | 7.963 | 1.02× | 115/218 | 3/3 |
| qwen38 | recent | copy → 64 | 2.066 | 7.143 | 0.91× | 141/141 | 3/3 |
| qwen38 | recent | zh → 64 | 0.522 | 11.587 | 0.67× | 102/252 | 3/3 |
| qwen38 | recent | code → 64 | 0.534 | 9.162 | 0.69× | 126/183 | 3/3 |
| qwen38 | fixed 33,280 | 32 → 64 | 0.652 | 11.386 | 0.71× | 114/222 | 3/3 |
| qwen38 | fixed 33,280 | copy → 64 | 1.613 | 8.486 | 0.77× | 132/168 | 3/3 |
| qwen38 | fixed 33,280 | zh → 64 | 0.552 | 13.889 | 0.56× | 57/378 | 3/3 |
| qwen38 | fixed 33,280 | code → 64 | 0.509 | 6.132 | 1.03× | 128/177 | 3/3 |
| qwen38 | rank 256 | 32 → 64 | 0.661 | 9.663 | 0.84× | 115/218 | 3/3 |
| qwen38 | rank 256 | copy → 64 | 1.558 | 6.805 | 0.96× | 141/141 | 3/3 |
| qwen38 | rank 256 | zh → 64 | 0.515 | 10.460 | 0.75× | 78/318 | 3/3 |
| qwen38 | rank 256 | code → 64 | 0.517 | 6.095 | 1.04× | 125/186 | 3/3 |
