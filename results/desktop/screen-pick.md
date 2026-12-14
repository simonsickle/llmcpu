# Bounded greedy vocabulary search

A compact matrix estimates every token score. Each row carries the length of the error between the stored row and its estimate, plus a rounding allowance. For the actual quantized activation, that length times the activation norm bounds the score error. The dual version also bounds the score with the L3 norm of the residual and the L3/2 norm of the activation. The subspace version adds a bound from eight fixed directions, the actual projection coefficients and the remaining activation. The screen uses the smallest available upper bound for each token. Each worker scores a promising eligible row with the original weights to establish a lower bound. Only rows that could reach that bound need another full dot product.

The shadow graph computes both heads on the same input and returns the original scores. For each step it checks all bounds, bit patterns for the retained scores and inclusion of the highest scoring tokens both before and after excluding end and suppressed tokens. A second run uses only the screened graph. Its generated token IDs must match the shadow run on every prompt. Screened scores are unsuitable for probability or grammar requests.

The balanced implementation checks eight bounds at once and compacts the surviving IDs in ascending order. It divides exact score work by the number of candidates. The full shadow head still compares the same vocabulary.

The prefetch loop gathers sorted Q8_0 rows. It prepares a single input correction per worker and looks two surviving rows ahead. The shadow compares every retained score with the original matrix on the same input.

Fit minimizes a weighted squared error plus 15 times its squared projection onto the eight calibrated directions. The encoder alternates integer coordinate updates and eight-dimensional linear solves. The decoder uses the same 14-byte blocks and checked bounds as the uniform subspace estimate.

The sign pass reads the residual signs only for rows that survive the first bound. For each row it checks the corrected estimate against the complete score, including rows discarded by the second bound. The extra storage column includes both files.

| Model | Bits | Bound | Extra MiB | Steps | Scores checked | Exact rows | Mean retained | Worst step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| qwen4 | 3 | Fitted + prefetch + sign | 278.6 | 576 | 143,032,320 | 262,624 | 0.184% | 9.385% |
| qwen4 | 3 | Fitted + prefetch | 216.0 | 576 | 143,032,320 | 11,797,277 | 8.248% | 90.315% |

| Model | Estimate | Sign MiB | Rows rechecked | Before | After | Worst before | Worst after |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen4 | Fitted | 62.5 | 11,797,277 | 8.248% | 0.184% | 90.315% | 9.385% |

The fraction retained counts full rows after the estimate. The CPU still reads the complete compact matrix, radii and a few seed rows. See the separate latency measurements for the cost of this work. These tests cover the recorded prompts, weights and arithmetic. They do not establish equivalence for other samplers or models.
