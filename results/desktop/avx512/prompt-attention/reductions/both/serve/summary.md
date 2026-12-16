# AVX-512 maximum and softmax on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)

A and B request the same wide products, transposed keys and uniform mask shortcuts. B also requests the maximum and softmax reductions. The AVX2 control disables wide execution on both servers.

| Check | Requests per path | FP32 values per path | Product A / B | Pack A / B | Mask A / B | Maximum A / B | Softmax A / B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/reduce102-mapped-check.json.gz) | 3 | 1,823,232 | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 | 0 / 1 |
| [AVX2 control](raw/reduce102-mapped-avx2-check.json.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Feature counts record first use in each server. Each check matched the [earlier combined prefill](../../../mask/rows/serve/summary.md) and its three preceding comparisons at the same dispatch setting. The checks compare all score-vector digests, prompt IDs, generated IDs, text, stop reasons and cached work.
