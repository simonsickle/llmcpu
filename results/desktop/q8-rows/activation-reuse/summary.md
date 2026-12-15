# AVX-512 activation reuse in single-token graphs

[Protocol](README.md) · [Native checks](native/build.log) · [Build identities](receipt.json) · [File hashes](SHA256SUMS)

The linked guard checked 233,696 FP32 scores, 180 refusals and 16 replacements at the same activation address. Eleven separate disabled-control processes declined the product.

Across these captures, **67,780,608 FP32 values** matched the corresponding position in the original dispatch reference byte for byte. This counts repeated positions, warm-ups and prefill. The timer covers only the single-token graphs.

## Qwen3 0.6B Q8_0

[Instrumented trace](raw/q8single62-qwen3-0.6b-trace.json) · [Console](raw/q8single62-qwen3-0.6b-trace.log) · 1,823,232 FP32 values compared

The trace checks every dispatched weight matrix and output interval. Counts below are per singleton graph. They exclude the eight-token prefill.

| Arm | Row tickets | Activation preparations | Eight-row products |
| --- | ---: | ---: | ---: |
| Current | 4,044 | 4,044 | 62,000 |
| Reuse | 4,044 | 591 | 62,000 |
| Head 512 | 3,153 | 3,153 | 62,000 |
| Both | 3,153 | 591 | 62,000 |

[Paired clocks](raw/q8single62-qwen3-0.6b-time.json) · [Console](raw/q8single62-qwen3-0.6b-time.log) · 27,348,480 FP32 values compared

Each arm runs eight singleton graphs in each of four rounds. Milliseconds are the median of the four per-round averages.

| Arm | Wall ms per graph | Process CPU ms per graph |
| --- | ---: | ---: |
| Current | 21.849 | 65.006 |
| Reuse | 21.755 | 64.716 |
| Head 512 | 22.022 | 65.173 |
| Both | 22.349 | 66.423 |

Each ratio divides the first arm’s total time by the second’s within a round. Values above one favor the second arm. Wins count strictly shorter wall intervals for the second arm. The range covers all four individual wall ratios. The order columns separate rounds by which arm ran first.

| First arm | Second arm | Paired wall (wins) | Round range | CPU | First earlier | Second earlier |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Current | Reuse | 1.0004× (2/4) | 0.9496–1.0499× | 1.0001× | 0.9997× | 1.0004× |
| Current | Head 512 | 1.0123× (3/4) | 0.6098–1.0267× | 1.0164× | 1.0177× | 0.8129× |
| Current | Both | 1.0003× (2/4) | 0.9328–1.0453× | 0.9959× | 1.0136× | 0.9757× |
| Reuse | Both | 1.0100× (2/4) | 0.8885–1.0802× | 1.0077× | 1.0571× | 0.9372× |
| Head 512 | Both | 0.9794× (2/4) | 0.9248–1.7142× | 0.9798× | 1.3584× | 0.9406× |

## GPT-OSS 20B MXFP4

[Instrumented trace](raw/q8single62-gpt-oss-20b-trace.json) · [Console](raw/q8single62-gpt-oss-20b-trace.log) · 2,413,056 FP32 values compared

The trace checks every dispatched weight matrix and output interval. Counts below are per singleton graph. They exclude the eight-token prefill.

| Arm | Row tickets | Activation preparations | Eight-row products |
| --- | ---: | ---: | ---: |
| Current | 3,084 | 3,084 | 49,088 |
| Reuse | 3,084 | 291 | 49,088 |
| Head 512 | 1,905 | 1,905 | 49,088 |
| Both | 1,905 | 291 | 49,088 |

[Paired clocks](raw/q8single62-gpt-oss-20b-time.json) · [Console](raw/q8single62-gpt-oss-20b-time.log) · 36,195,840 FP32 values compared

Each arm runs eight singleton graphs in each of four rounds. Milliseconds are the median of the four per-round averages.

| Arm | Wall ms per graph | Process CPU ms per graph |
| --- | ---: | ---: |
| Current | 76.468 | 228.132 |
| Reuse | 72.069 | 215.480 |
| Head 512 | 73.608 | 219.981 |
| Both | 81.419 | 242.737 |

Each ratio divides the first arm’s total time by the second’s within a round. Values above one favor the second arm. Wins count strictly shorter wall intervals for the second arm. The range covers all four individual wall ratios. The order columns separate rounds by which arm ran first.

| First arm | Second arm | Paired wall (wins) | Round range | CPU | First earlier | Second earlier |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Current | Reuse | 0.9914× (2/4) | 0.8983–1.1432× | 0.9912× | 0.9914× | 1.0208× |
| Current | Head 512 | 1.0193× (3/4) | 0.8304–1.1879× | 1.0175× | 0.9311× | 1.0973× |
| Current | Both | 0.8796× (1/4) | 0.7605–1.1120× | 0.8803× | 0.7754× | 1.0404× |
| Reuse | Both | 0.9302× (2/4) | 0.6913–1.1008× | 0.9331× | 0.7366× | 1.0897× |
| Head 512 | Both | 0.9391× (1/4) | 0.6653–1.0776× | 0.9420× | 0.8138× | 0.9967× |

Physical call counts come from a separate trace executable. The timer keeps the common matrix wrapper and worker checks. Four rounds give two observations per order. These graph timings do not establish a production server speedup.
