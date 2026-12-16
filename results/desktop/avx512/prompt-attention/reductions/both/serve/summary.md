# AVX-512 maximum and softmax on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)

A and B request the same wide products, transposed keys and uniform mask shortcuts. B also requests the maximum and softmax reductions. The AVX2 control disables wide execution on both servers.

| Check | Requests per path | FP32 values per path | Product A / B | Pack A / B | Mask A / B | Maximum A / B | Softmax A / B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/reduce102-mapped-check.json.gz) | 3 | 1,823,232 | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 | 0 / 1 |
| [AVX2 control](raw/reduce102-mapped-avx2-check.json.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Feature counts record first use in each server. Each check matched the [earlier combined prefill](../../../mask/rows/serve/summary.md) and its three preceding comparisons at the same dispatch setting. The checks compare all score-vector digests, prompt IDs, generated IDs, text, stop reasons and cached work.

[Timing data](raw/reduce102-mapped-time.json.gz) · [Console log](raw/reduce102-mapped-time.log.gz)

Prompt times are medians reported by the server. Rates use the prompt length divided by each median time. Each ratio divides A's time by B's within a matched pair. Above one favors B. The order columns split the six pairs by which server ran first. Combined divides total A time by total B time.

| IDs | A ms | B ms | A tokens/s | B tokens/s | Median ratio | B wins | A runs first | B runs first | Combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1411.44 | 1339.84 | 362.75 | 382.14 | 1.0413× | 6/6 | 1.1222× | 1.0176× | 1.0586× |
| 2,048 | 8202.74 | 7725.41 | 249.67 | 265.10 | 1.0636× | 4/6 | 0.9836× | 1.0752× | 1.0563× |
| 4,096 | 21476.18 | 19922.06 | 190.72 | 205.60 | 1.0566× | 6/6 | 1.0510× | 1.0617× | 1.0760× |

The client clock starts before the HTTP request. The first interval ends at the first streamed ID. The full interval includes the remaining three IDs and the end of the response.

| IDs | A first ms | B first ms | First ratio | A full ms | B full ms | Full ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1412.82 | 1341.19 | 1.0414× | 1490.58 | 1418.39 | 1.0340× |
| 2,048 | 8208.94 | 7732.32 | 1.0636× | 8342.59 | 7858.25 | 1.0614× |
| 4,096 | 21479.82 | 19924.84 | 1.0567× | 21662.77 | 20143.73 | 1.0575× |

## Total time across the measured requests

Each path processes 39,936 input IDs and delivers 72 output IDs in 18 requests. The table sums each path's measured intervals. Warm-ups, server startup and tokenization are excluded.

| Interval | A seconds | B seconds | A / B |
| --- | ---: | ---: | ---: |
| Server prompt | 186.262 | 174.093 | 1.0699× |
| To first streamed ID | 186.315 | 174.146 | 1.0699× |
| Full response | 188.746 | 176.472 | 1.0695× |
