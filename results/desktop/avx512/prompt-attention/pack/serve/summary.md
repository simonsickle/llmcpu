# AVX-512 key transpose on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture identities](captures.json)

Both paths run the wide matrix products. B also transposes each key panel with AVX-512. Each request recomputes its entire prompt. The executable, mapped Q8_0 weights and three Linux workers are the same for both paths. The AVX2 control disables both wide paths.

| Check | Requests per path | Prompt IDs per path | FP32 values per path | Tile markers A / B | Pack markers A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/pack97-mapped-check.json.gz) | 3 | 6,656 | 1,823,232 | 1 / 1 | 0 / 1 |
| [AVX2 control](raw/pack97-mapped-avx2-check.json.gz) | 3 | 6,656 | 1,823,232 | 0 / 0 | 0 / 0 |

Each marker records first use in a process. All sampled positions matched on pre-sampling FP32 score hashes. Each pair also agreed on response text, token IDs and the stop reason. Each check matched the [earlier tile comparison](../../serve/summary.md) at all three lengths.
