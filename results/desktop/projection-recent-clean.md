# Draft vocabulary search

Recent includes low-ID and control tokens, the last 2,048 context tokens, and high scores from up to 16 target steps in this request. A 4 KiB array stores 1,024 approximate winners per step. It keeps the top 192 and rounds repacked Q4_0 rows to tiles of eight. Only the draft uses this list. [NanoSpec](https://arxiv.org/abs/2605.26444) motivated testing a context-dependent vocabulary.

Each draft starts from the same quantized prediction head. The experiment fits a basis to the local head weights without prompts or training. A small projection estimates all remaining vocabulary scores after reserving a common prefix and the last 512 entries. The CPU scores selected rows again with the original weights. The target always checks the proposal against its complete vocabulary.


Timing runs disable the shadow comparison and use a fresh, uncached prompt each time. Times are medians in seconds. Speedup and ID agreement use the full draft as reference. An exact retained score does not imply that the shortlist contains every winner.

| Model | Head | Input → output | TTFT | End | Speedup | Accepted | Same output IDs |
|---|---|---|---:|---:|---:|---:|---:|
| qwen38 | full | 32 → 64 | 0.614 | 7.733 | 1.00× | 120/204 | 3/3 |
| qwen38 | full | copy → 64 | 1.513 | 6.333 | 1.00× | 141/141 | 3/3 |
| qwen38 | full | zh → 64 | 0.507 | 8.065 | 1.00× | 114/216 | 3/3 |
| qwen38 | full | code → 64 | 0.514 | 6.323 | 1.00× | 128/177 | 3/3 |
| qwen38 | recent | 32 → 64 | 0.658 | 7.635 | 1.01× | 115/218 | 3/3 |
| qwen38 | recent | copy → 64 | 1.490 | 6.110 | 1.04× | 141/141 | 3/3 |
| qwen38 | recent | zh → 64 | 0.497 | 8.006 | 1.01× | 102/252 | 3/3 |
| qwen38 | recent | code → 64 | 0.563 | 5.944 | 1.06× | 126/183 | 3/3 |
| qwen38 | fixed 33,280 | 32 → 64 | 0.641 | 7.065 | 1.09× | 114/222 | 3/3 |
| qwen38 | fixed 33,280 | copy → 64 | 1.481 | 6.361 | 1.00× | 132/168 | 3/3 |
| qwen38 | fixed 33,280 | zh → 64 | 0.507 | 12.378 | 0.65× | 57/378 | 3/3 |
| qwen38 | fixed 33,280 | code → 64 | 0.505 | 6.120 | 1.03× | 128/177 | 3/3 |
| qwen38 | rank 256 | 32 → 64 | 0.719 | 9.550 | 0.81× | 115/218 | 3/3 |
| qwen38 | rank 256 | copy → 64 | 1.752 | 7.866 | 0.81× | 141/141 | 3/3 |
| qwen38 | rank 256 | zh → 64 | 0.490 | 13.349 | 0.60× | 78/318 | 3/3 |
| qwen38 | rank 256 | code → 64 | 0.494 | 6.578 | 0.96× | 125/186 | 3/3 |
