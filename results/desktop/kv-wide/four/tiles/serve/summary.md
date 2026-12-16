# Qwen3 4B interleaved KV traversal on three CPU workers

[Method](README.md) · [Build](../build.json) · [Capture identities](captures.json)

The score run includes ordinary attention. The four paired variants cross traversal order with software prefetch on the same mapped GGUF and server executable.

| Check | Requests per path | FP32 values per path | Pair markers | Hint markers | Four-query markers | Tile markers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/tile96-mapped-check.json.gz) | 4 | 10,331,648 | 0 / 1 / 1 / 1 / 1 | 0 / 0 / 1 / 0 / 1 | 0 / 1 / 1 / 1 / 1 | 0 / 0 / 0 / 1 / 1 |
| [AVX2 control](raw/tile96-mapped-avx2-check.json.gz) | 4 | 10,331,648 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 |

Marker counts follow control / pair / hint / tile / both order. Each marker logs the first selection. The automatic check reproduced 34 score vectors per path from the [earlier plain 4B run](../../../raw/kvbench65-check-qwen3-4b.json.gz), including 32 independently checked singleton steps. The other vectors cover the two one-token branches.
