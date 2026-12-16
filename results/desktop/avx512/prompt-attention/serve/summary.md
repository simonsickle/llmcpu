# AVX-512 prompt attention on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture identities](captures.json)

A uses the original attention path. B requests AVX-512 matrix products. Each request recomputes its entire prompt. The executable, mapped Q8_0 weights and three Linux workers are the same for both paths. The AVX2 control disables both wide paths.

| Check | Requests per path | Prompt IDs per path | FP32 values per path | Tile markers A / B |
| --- | ---: | ---: | ---: | ---: |
| [Automatic](raw/fa97-mapped-check.json.gz) | 3 | 6,656 | 1,823,232 | 0 / 1 |
| [AVX2 control](raw/fa97-mapped-avx2-check.json.gz) | 3 | 6,656 | 1,823,232 | 0 / 0 |

Each marker records first use in a process. All sampled positions matched on pre-sampling FP32 score hashes. Each pair also agreed on response text, token IDs and the stop reason. The 2,048-token prompt also matched four score vectors and winning IDs from the [earlier CPU server](../../../kv-wide/server/summary.md).

[Timing data](raw/fa97-mapped-time.json.gz) · [Console log](raw/fa97-mapped-time.log.gz)

Prompt times are medians reported by the server. Rates use the prompt length divided by each median time. Each ratio divides A's time by B's within a matched pair. Above one favors B. The order columns split the six pairs by which server ran first. Combined divides total A time by total B time.

| IDs | A ms | B ms | A tokens/s | B tokens/s | Median ratio | B wins | A runs first | B runs first | Combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1489.76 | 1455.86 | 343.68 | 351.68 | 0.9932× | 2/6 | 0.9478× | 0.9959× | 1.0169× |
| 2,048 | 9193.75 | 8745.56 | 222.76 | 234.18 | 1.0716× | 6/6 | 1.0605× | 1.0891× | 1.0711× |
| 4,096 | 27826.78 | 25677.10 | 147.20 | 159.52 | 1.0870× | 6/6 | 1.0903× | 1.0634× | 1.0937× |

The client clock starts before the HTTP request. The first interval ends at the first streamed ID. The full interval includes the remaining three IDs and the end of the response.

| IDs | A first ms | B first ms | First ratio | A full ms | B full ms | Full ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1492.87 | 1457.54 | 0.9931× | 1564.52 | 1526.45 | 0.9881× |
| 2,048 | 9195.86 | 8749.49 | 1.0713× | 9294.87 | 8880.21 | 1.0675× |
| 4,096 | 27830.48 | 25681.10 | 1.0868× | 27997.61 | 25860.98 | 1.0850× |
