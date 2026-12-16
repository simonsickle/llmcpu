# AVX-512 prompt attention on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture identities](captures.json)

A uses the original attention path. B requests AVX-512 matrix products. Each request recomputes its entire prompt. The executable, mapped Q8_0 weights and three Linux workers are the same for both paths. The AVX2 control disables both wide paths.

| Check | Requests per path | Prompt IDs per path | FP32 values per path | Tile markers A / B |
| --- | ---: | ---: | ---: | ---: |
| [Automatic](raw/fa97-mapped-check.json.gz) | 3 | 6,656 | 1,823,232 | 0 / 1 |
| [AVX2 control](raw/fa97-mapped-avx2-check.json.gz) | 3 | 6,656 | 1,823,232 | 0 / 0 |

Each marker records first use in a process. All sampled positions matched on pre-sampling FP32 score hashes. Each pair also agreed on response text, token IDs and the stop reason. The 2,048-token prompt also matched four score vectors and winning IDs from the [earlier CPU server](../../../kv-wide/server/summary.md).
