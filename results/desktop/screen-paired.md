# Bounded greedy vocabulary search

A compact matrix estimates every token score. Each row carries the length of the error between the stored row and its estimate, plus a rounding allowance. For the actual quantized activation, that length times the activation norm bounds the score error. The dual version also bounds the score with the L3 norm of the residual and the L3/2 norm of the activation. The subspace version adds a bound from eight fixed directions, the actual projection coefficients and the remaining activation. The screen uses the smallest available upper bound for each token. Each worker scores a promising eligible row with the original weights to establish a lower bound. Only rows that could reach that bound need another full dot product.

The shadow graph computes both heads on the same input and returns the original scores. For each step it checks all bounds, bit patterns for the retained scores and inclusion of the highest scoring tokens both before and after excluding end and suppressed tokens. A second run uses only the screened graph. Its generated token IDs must match the shadow run on every prompt. Screened scores are unsuitable for probability or grammar requests.

Paired proposals use one weight unpack for two verification inputs. Both columns keep their original independent scales, sums and bounds. The counts include discarded guesses and any checkpoint replays, matched to the sampler’s per-group acceptance counts. Each anchor and proposal has its own complete reference scores. The shadow and screened runs must agree on output IDs and proposal acceptance counts.

Fit minimizes a weighted squared error plus 15 times its squared projection onto the eight calibrated directions. The encoder alternates integer coordinate updates and eight-dimensional linear solves. The decoder uses the same 14-byte blocks and checked bounds as the uniform subspace estimate.

The sign pass reads the residual signs only for rows that survive the first bound. For each row it checks the corrected estimate against the complete score, including rows discarded by the second bound. The extra storage column includes both files.

| Model | Bits | Bound | Extra MiB | Steps | Scores checked | Exact rows | Mean retained | Worst step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| inkling2 | 3 | Fitted + splice 31 + sign | 253.1 | 327 | 65,418,966 | 3,250 | 0.005% | 0.284% |
| inkling2 | 3 | Fitted + splice 7 | 196.4 | 400 | 80,023,200 | 69,000 | 0.086% | 7.682% |
| qwen4 | 3 | Fitted + splice 31 + sign | 278.6 | 324 | 80,455,680 | 9,772 | 0.012% | 0.452% |
| qwen4 | 3 | Fitted + splice 7 | 216.0 | 396 | 98,334,720 | 682,783 | 0.694% | 28.996% |

| Model | Estimate | Sign MiB | Rows rechecked | Before | After | Worst before | Worst after |
|---|---|---:|---:|---:|---:|---:|---:|
| inkling2 | Fitted | 56.7 | 62,178 | 0.095% | 0.005% | 7.682% | 0.284% |
| qwen4 | Fitted | 62.5 | 207,413 | 0.258% | 0.012% | 9.744% | 0.452% |

The fraction retained counts full rows after the estimate. The CPU still reads the complete compact matrix, radii and a few seed rows. See the separate latency measurements for the cost of this work. These tests cover the recorded prompts, weights and arithmetic. They do not establish equivalence for other samplers or models.
