# AVX-512 key transpose on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture identities](captures.json)

Both paths run the wide matrix products. B also transposes each key panel with AVX-512. Each request recomputes its entire prompt. The executable, mapped Q8_0 weights and three Linux workers are the same for both paths. The AVX2 control disables both wide paths.

| Check | Requests per path | Prompt IDs per path | FP32 values per path | Tile markers A / B | Pack markers A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/pack97-mapped-check.json.gz) | 3 | 6,656 | 1,823,232 | 1 / 1 | 0 / 1 |
| [AVX2 control](raw/pack97-mapped-avx2-check.json.gz) | 3 | 6,656 | 1,823,232 | 0 / 0 | 0 / 0 |

Each marker records first use in a process. All sampled positions matched on pre-sampling FP32 score hashes. Each pair also agreed on response text, token IDs and the stop reason. Each check matched the [earlier tile comparison](../../serve/summary.md) at all three lengths.

[Timing data](raw/pack97-mapped-time.json.gz) · [Console log](raw/pack97-mapped-time.log.gz)

Prompt times are medians reported by the server. Rates use the prompt length divided by each median time. Each ratio divides A's time by B's within a matched pair. Above one favors B. The order columns split the six pairs by which server ran first. Combined divides total A time by total B time.

| IDs | A ms | B ms | A tokens/s | B tokens/s | Median ratio | B wins | A runs first | B runs first | Combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1540.25 | 1439.62 | 332.41 | 355.65 | 1.0547× | 5/6 | 1.0471× | 1.0624× | 1.0974× |
| 2,048 | 9189.18 | 8235.87 | 222.87 | 248.67 | 1.0882× | 5/6 | 1.0493× | 1.1271× | 1.1103× |
| 4,096 | 26473.80 | 22274.27 | 154.72 | 183.89 | 1.1820× | 6/6 | 1.1776× | 1.1864× | 1.1844× |

The client clock starts before the HTTP request. The first interval ends at the first streamed ID. The full interval includes the remaining three IDs and the end of the response.

| IDs | A first ms | B first ms | First ratio | A full ms | B full ms | Full ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 1550.94 | 1445.65 | 1.0595× | 1658.57 | 1522.44 | 1.0669× |
| 2,048 | 9191.39 | 8238.10 | 1.0882× | 9347.00 | 8378.73 | 1.0885× |
| 4,096 | 26477.15 | 22280.03 | 1.1818× | 26672.57 | 22463.90 | 1.1815× |
