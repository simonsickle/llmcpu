# AVX-512 masks on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)

Both servers request AVX-512 attention products and key packing. Only B requests the additional mask path. The AVX2 control disables wide execution on both servers.

| Check | Requests per path | FP32 values per path | Tile markers A / B | Pack markers A / B | Mask markers A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/mask98-mapped-check.json.gz) | 3 | 1,823,232 | 1 / 1 | 1 / 1 | 0 / 1 |
| [AVX2 control](raw/mask98-mapped-avx2-check.json.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 |

Each marker reports first use in a process. Every check matched the earlier [tiled products](../../serve/summary.md) and [key packing](../../pack/serve/summary.md) runs at the same dispatch setting. The checks compare all score-vector digests, prompt IDs, generated IDs, text, stop reasons and cached work.

[Timing data](raw/mask98-mapped-time.json.gz) · [Console log](raw/mask98-mapped-time.log.gz)

Prompt times are medians reported by the server. Rates use the prompt length divided by each median time. Each ratio divides A's time by B's within a matched pair. Above one favors B. The order columns split the six pairs by which server ran first. Combined divides total A time by total B time.

| IDs | A ms | B ms | A tokens/s | B tokens/s | Median ratio | B wins | A runs first | B runs first | Combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1891.76 | 1897.94 | 270.65 | 269.77 | 1.0060× | 3/6 | 0.9813× | 1.0307× | 1.0484× |
| 2,048 | 8792.03 | 7794.14 | 232.94 | 262.76 | 1.0719× | 5/6 | 1.0663× | 1.0774× | 1.0748× |
| 4,096 | 23385.09 | 23592.56 | 175.15 | 173.61 | 1.0622× | 5/6 | 1.0063× | 1.0871× | 1.0610× |

The client clock starts before the HTTP request. The first interval ends at the first streamed ID. The full interval includes the remaining three IDs and the end of the response.

| IDs | A first ms | B first ms | First ratio | A full ms | B full ms | Full ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1896.76 | 1906.88 | 1.0055× | 1993.40 | 1995.05 | 0.9974× |
| 2,048 | 8795.90 | 7800.07 | 1.0715× | 8905.19 | 7922.80 | 1.0682× |
| 4,096 | 23390.33 | 23599.10 | 1.0618× | 23563.55 | 23828.19 | 1.0590× |
