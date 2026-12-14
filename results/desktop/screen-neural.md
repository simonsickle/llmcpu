# Bounded greedy vocabulary search

A compact matrix estimates every token score. Each row carries the length of the error between the stored row and its estimate, plus a rounding allowance. For the actual quantized activation, that length times the activation norm bounds the score error. The dual version also bounds the score with the L3 norm of the residual and the L3/2 norm of the activation. The subspace version adds a bound from eight fixed directions, the actual projection coefficients and the remaining activation. The screen uses the smallest available upper bound for each token. Each worker scores a promising eligible row with the original weights to establish a lower bound. Only rows that could reach that bound need another full dot product.

The shadow graph computes both heads on the same input and returns the original scores. For each step it checks all bounds, bit patterns for the retained scores and inclusion of the highest scoring tokens both before and after excluding end and suppressed tokens. A second run uses only the screened graph. Its generated token IDs must match the shadow run on every prompt. Screened scores are unsuitable for probability or grammar requests.

With MTP or DSpark only the main model uses bounded scores. The draft keeps its full head and the sampler sees its original candidates. Each request checks the actual recurrent rollback window. Drafted and accepted counts must agree in both modes.

Paired proposals use one weight unpack for two verification inputs. Both columns keep their original independent scales, sums and bounds. The counts include discarded guesses and any checkpoint replays, matched to the sampler’s per-group acceptance counts. Each anchor and proposal has its own complete reference scores. The shadow and screened runs must agree on output IDs and proposal acceptance counts.

Fit minimizes a weighted squared error plus 15 times its squared projection onto the eight calibrated directions. The encoder alternates integer coordinate updates and eight-dimensional linear solves. The decoder uses the same 14-byte blocks and checked bounds as the uniform subspace estimate.

| Model | Bits | Bound | Extra MiB | Steps | Scores checked | Exact rows | Mean retained | Worst step |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| inkling2 | 3 | Fitted + neural 4 | 196.4 | 760 | 152,044,080 | 745,122 | 0.490% | 31.060% |
| qwen4 | 3 | Fitted + neural 3 | 216.0 | 588 | 146,012,160 | 21,157,106 | 14.490% | 96.879% |

The fraction retained counts full rows after the estimate. The CPU still reads the complete compact matrix, radii and a few seed rows. See the separate latency measurements for the cost of this work. These tests cover the recorded prompts, weights and arithmetic. They do not establish equivalence for other samplers or models.
