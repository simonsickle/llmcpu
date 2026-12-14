# Draft vocabulary search

The [Q4_0 assembly](matrix-methods.md#one-correction-for-eight-draft-rows) shares the signed-nibble correction across eight rows. The shadow test retains the original full projection as the reference. Timing enables the new kernel on the full head and on selected rows.

Recent includes low-ID and control tokens, the last 2,048 context tokens, and high scores from up to 16 target steps in this request. A 4 KiB array stores 1,024 approximate winners per step. It keeps the top 192 and rounds repacked Q4_0 rows to tiles of eight. Only the draft uses this list. [NanoSpec](https://arxiv.org/abs/2605.26444) motivated testing a context-dependent vocabulary.

Each draft starts from the same quantized prediction head. The experiment fits a basis to the local head weights without prompts or training. A small projection estimates all remaining vocabulary scores after reserving a common prefix and the last 512 entries. The CPU scores selected rows again with the original weights. The target always checks the proposal against its complete vocabulary.

The shadow test computes both versions on the same hidden vector and returns the original full draft scores. Coverage measures how often the candidate set includes the full head’s unique winner. Reserved counts wins by the always included IDs. Fixed counts wins that a static list with the first 32,768 and last 512 IDs would have captured on the same steps. Beyond fixed counts successful search results outside that list. The last column checks bitwise equality of all retained FP32 scores.

| Model | Rank | Rows per step | Reserved | Fixed | Beyond fixed | Included / steps | Coverage | Different scores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen4 | Recent | 17212 | 205 | 306 | 119 | 422/445 | 94.8% | 0/7659400 |
| qwen4 | 256 | 12800 | 205 | 306 | 98 | 396/445 | 89.0% | 0/5696000 |

Timing runs disable the shadow comparison and use a fresh, uncached prompt each time. Times are medians in seconds. Speedup and ID agreement use the full draft as reference. An exact retained score does not imply that the shortlist contains every winner.

| Model | Head | Input → output | TTFT | End | Speedup | Accepted | Same output IDs |
|---|---|---|---:|---:|---:|---:|---:|
| qwen4 | full | 32 → 64 | 0.277 | 2.638 | 1.00× | 111/225 | 3/3 |
| qwen4 | full | copy → 64 | 0.529 | 2.083 | 1.00× | 141/141 | 3/3 |
| qwen4 | full | code → 64 | 0.201 | 2.176 | 1.00× | 126/186 | 3/3 |
| qwen4 | full | zh → 64 | 0.191 | 3.002 | 1.00× | 96/273 | 3/3 |
| qwen4 | recent | 32 → 64 | 0.256 | 2.449 | 1.08× | 111/225 | 3/3 |
| qwen4 | recent | copy → 64 | 0.549 | 1.927 | 1.08× | 141/141 | 3/3 |
| qwen4 | recent | code → 64 | 0.195 | 1.890 | 1.15× | 126/186 | 3/3 |
| qwen4 | recent | zh → 64 | 0.195 | 2.789 | 1.08× | 93/282 | 3/3 |
