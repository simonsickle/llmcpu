# Qwen3 4B on three CPU workers

[Method](README.md) · [Build](../build.json) · [Capture identities](captures.json)

The control used ordinary attention. Pair processed two queries at a time. Hint also prefetched rows. The mapped GGUF and the server executable stayed the same.

| Check | Requests per path | FP32 values per path | Pair markers | Hint markers | Four-query markers |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/four95-mapped-check.json.gz) | 4 | 10,331,648 | 0 / 1 / 1 | 0 / 0 / 1 | 0 / 1 / 1 |
| [AVX2 control](raw/four95-mapped-avx2-check.json.gz) | 4 | 10,331,648 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Marker counts follow control / pair / hint order. Each marker logs the first selection. The automatic check reproduced 34 score vectors per path from the [earlier plain 4B run](../../raw/kvbench65-check-qwen3-4b.json.gz), including 32 independently checked singleton steps. The other vectors cover the two one-token branches.

[Timed requests](raw/four95-mapped-time.json.gz) · [Transcript](raw/four95-mapped-time.log.gz)

Each interval covers 16 streamed singleton steps after the first token. The two time columns give separate medians in milliseconds. Ratios divide A by B within a round. Above one favors B. Each order split has three rounds. Combined divides the two total times.

| Prompt IDs | A | B | A ms | B ms | Median ratio | B wins | A first | B first | Combined | Server ratio | Whole request ratio |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,049 | Control | Pair | 2021.09 | 1790.71 | 1.1153× | 5/6 | 1.0665× | 1.1385× | 1.1393× | 1.1162× | 1.1146× |
| 2,049 | Control | Hint | 2021.09 | 1768.49 | 1.2059× | 6/6 | 1.2120× | 1.1999× | 1.1609× | 1.2054× | 1.2084× |
| 2,049 | Pair | Hint | 1790.71 | 1768.49 | 1.0088× | 3/6 | 0.9531× | 1.1707× | 1.0189× | 1.0088× | 1.0018× |
| 3,585 | Control | Pair | 2428.57 | 1986.42 | 1.2961× | 6/6 | 1.3798× | 1.1600× | 1.2868× | 1.2965× | 1.3031× |
| 3,585 | Control | Hint | 2428.57 | 1761.63 | 1.4412× | 6/6 | 1.5285× | 1.3999× | 1.4053× | 1.4389× | 1.4478× |
| 3,585 | Pair | Hint | 1986.42 | 1761.63 | 1.0479× | 5/6 | 1.0812× | 1.0145× | 1.0921× | 1.0479× | 1.0654× |
