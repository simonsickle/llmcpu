# Scaling AVX-512 attention scores on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)

Both processes request the same wide products, key transpose, mask handling, maximum and softmax. B also requests scaling and zero-mask addition in registers on fully visible tiles. The AVX2 control disables AVX-512 and VNNI for both processes.

| Check | Requests per path | FP32 scores per path | Product A / B | Pack A / B | Mask A / B | Maximum A / B | Softmax A / B | Fused scores A / B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/score107-mapped-check.json.gz) | 3 | 1,823,232 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 |
| [AVX2 control](raw/score107-mapped-avx2-check.json.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Each marker counts first use per process. All score digests, prompt IDs, generated IDs, text, stop conditions and prompt work matched the [reduction comparison](../../reductions/both/serve/summary.md) and its four predecessors at the same CPU setting.

[Timing data](raw/score107-mapped-time.json.gz) · [Console log](raw/score107-mapped-time.log.gz)

Prompt times are medians reported by the server. Rates use the prompt length divided by each median time. Each ratio divides A's time by B's within a matched pair. Above one favors B. The order columns split the six pairs by which server ran first. Combined divides total A time by total B time.

| IDs | A ms | B ms | A tokens/s | B tokens/s | Median ratio | B wins | A runs first | B runs first | Combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1621.40 | 1833.48 | 315.78 | 279.25 | 1.0104× | 3/6 | 0.9039× | 1.1656× | 0.9598× |
| 2,048 | 8908.13 | 9031.72 | 229.90 | 226.76 | 1.0492× | 4/6 | 0.9380× | 1.0823× | 1.0301× |
| 4,096 | 23805.66 | 21453.81 | 172.06 | 190.92 | 1.0690× | 4/6 | 1.0316× | 1.1065× | 1.0823× |

The client clock starts before the HTTP request. The first interval ends at the first streamed ID. The full interval includes the remaining three IDs and the end of the response.

| IDs | A first ms | B first ms | First ratio | A full ms | B full ms | Full ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1622.30 | 1834.59 | 1.0104× | 1706.37 | 1921.62 | 1.0070× |
| 2,048 | 8909.82 | 9034.05 | 1.0493× | 9057.61 | 9185.96 | 1.0324× |
| 4,096 | 23812.97 | 21461.84 | 1.0691× | 24042.64 | 21676.86 | 1.0695× |

## Total time across the measured requests

Each path processes 39,936 input IDs and delivers 72 output IDs in 18 requests. The table sums each path's measured intervals. Warm-ups, server startup and tokenization are excluded.

| Interval | A seconds | B seconds | A / B |
| --- | ---: | ---: | ---: |
| Server prompt | 207.867 | 195.884 | 1.0612× |
| To first streamed ID | 207.951 | 195.961 | 1.0612× |
| Full response | 210.582 | 198.846 | 1.0590× |
