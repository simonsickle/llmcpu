# Bounded greedy vocabulary search

A compact matrix estimates every token score. Each row carries the length of the error between the stored row and its estimate, plus a rounding allowance. For the actual quantized activation, that length times the activation norm bounds the score error. The dual version also bounds the score with the L3 norm of the residual and the L3/2 norm of the activation. The subspace version adds a bound from eight fixed directions, the actual projection coefficients and the remaining activation. The screen uses the smallest available upper bound for each token. Each worker scores a promising eligible row with the original weights to establish a lower bound. Only rows that could reach that bound need another full dot product.

The shadow graph computes both heads on the same input and returns the original scores. For each step it checks all bounds, bit patterns for the retained scores and inclusion of the highest scoring tokens both before and after excluding end and suppressed tokens. A second run uses only the screened graph. Its generated token IDs must match the shadow run on every prompt. Screened scores are unsuitable for probability or grammar requests.

In the two-bit estimate each 32-value group uses eight bytes of codes and two bytes for a step whose low nibble carries a shared offset. The bounds refer to the final stored half and codes, including the approximation from that offset.

Axis stores a shared FP32 vector and one FP16 coefficient per vocabulary row. Each worker projects the original quantized input once. The estimate includes a rank-one correction. Bounds allow for both terms separately.

The sign pass reads the residual signs only for rows that survive the first bound. For each row it checks the corrected estimate against the complete score, including rows discarded by the second bound. The extra storage column includes both files.

| Model | Bits | Bound | Extra MiB | Steps | Scores checked | Exact rows | Mean retained | Worst step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| inkling2 | 2 | Axis + sign | 198.3 | 576 | 115,233,408 | 699,982 | 0.607% | 20.345% |
| inkling2 | 2 | Axis | 141.6 | 576 | 115,233,408 | 28,552,459 | 24.778% | 99.974% |
| qwen4 | 2 | Axis + sign | 218.4 | 576 | 143,032,320 | 15,698,054 | 10.975% | 96.414% |
| qwen4 | 2 | Axis | 155.9 | 576 | 143,032,320 | 62,420,801 | 43.641% | 99.830% |

| Model | Estimate | Sign MiB | Rows rechecked | Before | After | Worst before | Worst after |
|---|---|---:|---:|---:|---:|---:|---:|
| inkling2 | Axis | 56.7 | 28,552,459 | 24.778% | 0.607% | 99.974% | 20.345% |
| qwen4 | Axis | 62.5 | 62,420,801 | 43.641% | 10.975% | 99.830% | 96.414% |

The fraction retained counts full rows after the estimate. The CPU still reads the complete compact matrix, radii and a few seed rows. See the separate latency measurements for the cost of this work. These tests cover the recorded prompts, weights and arithmetic. They do not establish equivalence for other samplers or models.
