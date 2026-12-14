# Bounded greedy vocabulary search

A compact matrix estimates every token score. Each row carries the length of the error between the stored row and its estimate, plus a rounding allowance. For the actual quantized activation, that length times the activation norm bounds the score error. The dual version also bounds the score with the L3 norm of the residual and the L3/2 norm of the activation. The subspace version adds a bound from eight fixed directions, the actual projection coefficients and the remaining activation. The screen uses the smallest available upper bound for each token. Each worker scores a promising eligible row with the original weights to establish a lower bound. Only rows that could reach that bound need another full dot product.

The shadow graph computes both heads on the same input and returns the original scores. For each step it checks all bounds, bit patterns for the retained scores and inclusion of the highest scoring tokens both before and after excluding end and suppressed tokens. A second run uses only the screened graph. Its generated token IDs must match the shadow run on every prompt. Screened scores are unsuitable for probability or grammar requests.

| Model | Bits | Bound | Extra MiB | Steps | Scores checked | Exact rows | Mean retained | Worst step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| inkling2 | 3 | L2 | 194.0 | 576 | 115,233,408 | 618,102 | 0.536% | 22.474% |
| inkling2 | 3 | Dual | 194.8 | 576 | 115,233,408 | 548,295 | 0.476% | 22.469% |
| inkling2 | 3 | Subspace | 196.4 | 576 | 115,233,408 | 341,181 | 0.296% | 11.910% |
| qwen4 | 3 | L2 | 213.1 | 576 | 143,032,320 | 23,971,500 | 16.759% | 99.013% |
| qwen4 | 3 | Dual | 214.1 | 576 | 143,032,320 | 16,634,151 | 11.630% | 93.994% |
| qwen4 | 3 | Subspace | 216.0 | 576 | 143,032,320 | 13,855,569 | 9.687% | 93.143% |

The fraction retained counts full rows after the estimate. The CPU still reads the complete compact matrix, radii and a few seed rows. See the separate latency measurements for the cost of this work. These tests cover the recorded prompts, weights and arithmetic. They do not establish equivalence for other samplers or models.
