# Bounded greedy vocabulary search

A compact matrix estimates every token score. Each row carries the length of the error between the stored row and its estimate, plus a rounding allowance. For the actual quantized activation, that length times the activation norm bounds the score error. The dual version also bounds the score with the L3 norm of the residual and the L3/2 norm of the activation. The subspace version adds a bound from eight fixed directions, the actual projection coefficients and the remaining activation. The screen uses the smallest available upper bound for each token. Each worker scores a promising eligible row with the original weights to establish a lower bound. Only rows that could reach that bound need another full dot product.

The shadow graph computes the original and screened scores on the same input. For each step it checks all bounds, bit patterns for the retained scores and inclusion of the highest scoring tokens both before and after excluding end and suppressed tokens. A second run uses only the screened graph. Its generated token IDs must match the shadow run on every prompt. Screened scores are unsuitable for probability or grammar requests.

Recent uses only target rows with actual scores when it builds the next draft list. After checking every row against the full head, the shadow masks the same rejected rows for the draft history. Draft and acceptance counts must match the screened run. Each answer must also match a third run without drafting or screening.

Paired proposals use one weight unpack for two verification inputs. Both columns keep their original independent scales, sums and bounds. The counts include discarded guesses and any checkpoint replays, matched to the sampler’s per-group acceptance counts. Each anchor and proposal has its own complete reference scores. The shadow and screened runs must agree on output IDs and proposal acceptance counts.

Fit minimizes a weighted squared error plus 15 times its squared projection onto the eight calibrated directions. The encoder alternates integer coordinate updates and eight-dimensional linear solves. The decoder uses the same 14-byte blocks and checked bounds as the uniform subspace estimate.

The sign pass reads the residual signs only for rows that survive the first bound. For each row it checks the corrected estimate against the complete score, including rows discarded by the second bound. The extra storage column includes both files.

| Model | Bits | Bound | Extra MiB | Steps | Scores checked | Exact rows | Mean retained | Worst step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| inkling2 | 3 | Fitted + neural 4 + sign | 253.1 | 416 | 83,224,128 | 25,402 | 0.031% | 0.807% |
| qwen4 | 3 | Fitted + neural 3 + sign | 278.6 | 317 | 78,717,440 | 644,252 | 0.818% | 21.968% |

| Model | Estimate | Sign MiB | Rows rechecked | Before | After | Worst before | Worst after |
|---|---|---:|---:|---:|---:|---:|---:|
| inkling2 | Fitted | 56.7 | 612,456 | 0.736% | 0.031% | 31.060% | 0.807% |
| qwen4 | Fitted | 62.5 | 15,615,877 | 19.838% | 0.818% | 96.879% | 21.968% |

The fraction retained counts full rows after the estimate. The CPU still reads the complete compact matrix, radii and a few seed rows. See the separate latency measurements for the cost of this work. These tests cover the recorded prompts, weights and arithmetic. They do not establish equivalence for other samplers or models.
