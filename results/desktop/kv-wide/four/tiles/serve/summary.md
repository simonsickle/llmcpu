# Qwen3 4B interleaved KV traversal on three CPU workers

[Method](README.md) · [Build](../build.json) · [Capture identities](captures.json)

The score run includes ordinary attention. The four paired variants cross traversal order with software prefetch on the same mapped GGUF and server executable.

| Check | Requests per path | FP32 values per path | Pair markers | Hint markers | Four-query markers | Tile markers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/tile96-mapped-check.json.gz) | 4 | 10,331,648 | 0 / 1 / 1 / 1 / 1 | 0 / 0 / 1 / 0 / 1 | 0 / 1 / 1 / 1 / 1 | 0 / 0 / 0 / 1 / 1 |
| [AVX2 control](raw/tile96-mapped-avx2-check.json.gz) | 4 | 10,331,648 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |

Marker counts follow control / pair / hint / tile / both order. Each marker logs the first selection. The automatic check reproduced 34 score vectors per path from the [earlier plain 4B run](../../../raw/kvbench65-check-qwen3-4b.json.gz), including 32 independently checked singleton steps. The other vectors cover the two one-token branches.

[Timed requests](raw/tile96-mapped-time.json.gz) · [Transcript](raw/tile96-mapped-time.log.gz)

Each interval covers 16 streamed singleton steps after the first token. The two time columns give separate medians in milliseconds. Ratios divide A by B within a round. Above one favors B. Each order split has four rounds. Combined divides the two total times.

Pair versus Tile isolates interleaving with hints disabled. Hint versus Both compares the same policies with prefetch enabled. Tile versus Both isolates prefetch for the new traversal.

| Prompt IDs | A | B | A ms | B ms | Median ratio | B wins | A first | B first | Combined | Server ratio | Whole request ratio |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,049 | Pair | Hint | 1595.55 | 1650.30 | 1.0013× | 4/8 | 1.0984× | 0.9431× | 0.9978× | 1.0020× | 1.0088× |
| 2,049 | Pair | Tile | 1595.55 | 1667.94 | 1.0354× | 5/8 | 1.0354× | 0.9627× | 0.9953× | 1.0368× | 1.0151× |
| 2,049 | Pair | Both | 1595.55 | 1558.68 | 1.0050× | 4/8 | 1.0341× | 1.0050× | 1.0245× | 1.0049× | 0.9992× |
| 2,049 | Hint | Tile | 1650.30 | 1667.94 | 0.9795× | 3/8 | 1.0748× | 0.9628× | 0.9975× | 0.9795× | 0.9814× |
| 2,049 | Hint | Both | 1650.30 | 1558.68 | 1.0313× | 5/8 | 1.0313× | 1.0057× | 1.0268× | 1.0313× | 1.0237× |
| 2,049 | Tile | Both | 1667.94 | 1558.68 | 1.0035× | 4/8 | 1.0513× | 0.9783× | 1.0294× | 1.0035× | 1.0293× |
| 3,585 | Pair | Hint | 1942.29 | 1911.67 | 0.9841× | 4/8 | 1.1086× | 0.9645× | 1.0276× | 0.9844× | 0.9876× |
| 3,585 | Pair | Tile | 1942.29 | 1929.87 | 1.0153× | 5/8 | 1.0013× | 1.0153× | 1.0090× | 1.0159× | 1.0119× |
| 3,585 | Pair | Both | 1942.29 | 1875.32 | 1.0363× | 5/8 | 1.0846× | 0.9983× | 1.0310× | 1.0370× | 1.0325× |
| 3,585 | Hint | Tile | 1911.67 | 1929.87 | 0.9728× | 3/8 | 1.0296× | 0.9369× | 0.9819× | 0.9718× | 0.9615× |
| 3,585 | Hint | Both | 1911.67 | 1875.32 | 1.0205× | 4/8 | 1.0717× | 0.9371× | 1.0033× | 1.0205× | 1.0240× |
| 3,585 | Tile | Both | 1929.87 | 1875.32 | 1.0273× | 5/8 | 1.0450× | 1.0016× | 1.0218× | 1.0283× | 1.0501× |
