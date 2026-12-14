# Bounded greedy vocabulary search

A compact matrix estimates every token score. Each row carries the length of the error between the stored row and its estimate, plus a rounding allowance. For the actual quantized activation, that length times the activation norm bounds the score error. The dual version also bounds the score with the L3 norm of the residual and the L3/2 norm of the activation. The subspace version adds a bound from eight fixed directions, the actual projection coefficients and the remaining activation. The screen uses the smallest available upper bound for each token. Each worker scores a promising eligible row with the original weights to establish a lower bound. Only rows that could reach that bound need another full dot product.

The shadow graph computes both heads on the same input and returns the original scores. For each step it checks all bounds, bit patterns for the retained scores and inclusion of the highest scoring tokens both before and after excluding end and suppressed tokens. A second run uses only the screened graph. Its generated token IDs must match the shadow run on every prompt. Screened scores are unsuitable for probability or grammar requests.

The balanced implementation checks eight bounds at once and compacts the surviving IDs in ascending order. It divides exact score work by the number of candidates. The full shadow head still compares the same vocabulary.

Paired proposals use one weight unpack for two verification inputs. Both columns keep their original independent scales, sums and bounds. The counts include discarded guesses and any checkpoint replays, matched to the sampler’s per-group acceptance counts. Each anchor and proposal has its own complete reference scores. The shadow and screened runs must agree on output IDs and proposal acceptance counts.

Fit minimizes a weighted squared error plus 15 times its squared projection onto the eight calibrated directions. The encoder alternates integer coordinate updates and eight-dimensional linear solves. The decoder uses the same 14-byte blocks and checked bounds as the uniform subspace estimate.

The sign pass reads the residual signs only for rows that survive the first bound. For each row it checks the corrected estimate against the complete score, including rows discarded by the second bound. The extra storage column includes both files.

| Model | Bits | Bound | Extra MiB | Steps | Scores checked | Exact rows | Mean retained | Worst step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| inkling2 | 3 | Fitted + balanced + splice 7 + sign | 253.1 | 249 | 49,814,442 | 2,997 | 0.006% | 0.284% |
| inkling2 | 3 | Fitted + balanced | 196.4 | 576 | 115,233,408 | 251,511 | 0.218% | 7.682% |
| qwen4 | 3 | Fitted + balanced + splice 7 + sign | 278.6 | 246 | 61,086,720 | 8,833 | 0.014% | 0.447% |
| qwen4 | 3 | Fitted + balanced | 216.0 | 576 | 143,032,320 | 11,797,277 | 8.248% | 90.315% |

| Model | Estimate | Sign MiB | Rows rechecked | Before | After | Worst before | Worst after |
|---|---|---:|---:|---:|---:|---:|---:|
| inkling2 | Fitted | 56.7 | 53,535 | 0.107% | 0.006% | 7.682% | 0.284% |
| qwen4 | Fitted | 62.5 | 423,617 | 0.693% | 0.014% | 28.996% | 0.447% |

The fraction retained counts full rows after the estimate. The CPU still reads the complete compact matrix, radii and a few seed rows. See the separate latency measurements for the cost of this work. These tests cover the recorded prompts, weights and arithmetic. They do not establish equivalence for other samplers or models.
