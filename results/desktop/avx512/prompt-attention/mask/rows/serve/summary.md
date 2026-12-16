# Combined AVX-512 prefill on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)

A uses ordinary attention. B requests tiled products, packed keys and uniform mask handling. The candidate processes only valid query rows in the final partial tile. The AVX2 control disables wide execution on both servers.

| Check | Requests per path | FP32 values per path | Tile markers A / B | Pack markers A / B | Mask markers A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/rows98-mapped-check.json.gz) | 3 | 1,823,232 | 0 / 1 | 0 / 1 | 0 / 1 |
| [AVX2 control](raw/rows98-mapped-avx2-check.json.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 |

Each marker reports first use in a process. Every check matched the earlier [tiled products](../../../serve/summary.md), [key packing](../../../pack/serve/summary.md) and [mask](../../serve/summary.md) runs at the same dispatch setting. The checks compare all score-vector digests, prompt IDs, generated IDs, text, stop reasons and cached work.

[Timing data](raw/rows98-mapped-time.json.gz) · [Console log](raw/rows98-mapped-time.log.gz)

Prompt times are medians reported by the server. Rates use the prompt length divided by each median time. Each ratio divides A's time by B's within a matched pair. Above one favors B. The order columns split the six pairs by which server ran first. Combined divides total A time by total B time.

| IDs | A ms | B ms | A tokens/s | B tokens/s | Median ratio | B wins | A runs first | B runs first | Combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1565.00 | 1375.82 | 327.16 | 372.14 | 1.1358× | 6/6 | 1.1288× | 1.1428× | 1.1230× |
| 2,048 | 9626.30 | 7649.29 | 212.75 | 267.74 | 1.2985× | 6/6 | 1.3138× | 1.2831× | 1.3211× |
| 4,096 | 30042.26 | 20863.14 | 136.34 | 196.33 | 1.4658× | 6/6 | 1.3669× | 1.5078× | 1.4612× |

The client clock starts before the HTTP request. The first interval ends at the first streamed ID. The full interval includes the remaining three IDs and the end of the response.

| IDs | A first ms | B first ms | First ratio | A full ms | B full ms | Full ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1569.57 | 1377.37 | 1.1337× | 1650.35 | 1451.64 | 1.1292× |
| 2,048 | 9634.32 | 7655.96 | 1.2984× | 9767.61 | 7822.31 | 1.2856× |
| 4,096 | 30045.74 | 20871.63 | 1.4656× | 30221.52 | 21067.67 | 1.4613× |

## Total time across the measured requests

Each path processes 39,936 input IDs and delivers 72 output IDs in 18 requests. The table sums each path's measured intervals. Warm-ups, server startup and tokenization are excluded.

| Interval | A seconds | B seconds | A / B |
| --- | ---: | ---: | ---: |
| Server prompt | 253.563 | 179.873 | 1.4097× |
| To first streamed ID | 253.646 | 179.961 | 1.4095× |
| Full response | 255.949 | 182.270 | 1.4042× |
