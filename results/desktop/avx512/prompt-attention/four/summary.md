# Qwen3 4B prompt attention on three Linux workers

[Method](README.md) · [Captures](captures.json) · [Linux build](../windows/graphs/graphs.md)

A uses ordinary attention. B requests wide products, transposed keys and uniform mask handling. Both processes map the same Q4_K_M file. All three prompts start without cached input. Counts are per path. The last three columns count first-use markers in A / B order.

| CPU selection | Log | Requests | Prompt IDs | FP32 scores | Products | Pack | Mask |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/four104-mapped-check.json.gz) | [Console](raw/four104-mapped-check.log.gz) | 3 | 6,144 | 1,823,232 | 0 / 1 | 0 / 1 | 0 / 1 |
| [AVX2 control](raw/four104-mapped-avx2-check.json.gz) | [Console](raw/four104-mapped-avx2-check.log.gz) | 3 | 6,144 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 |

Both paths matched on inputs, score digests, generated IDs, text and prompt accounting. The 2,048 and 3,584 token prompts also matched the first four predictions in the [earlier 4B comparison](../../../kv-wide/four/serve/summary.md).
Both CPU settings matched across all 12 vocabulary vectors per path.
