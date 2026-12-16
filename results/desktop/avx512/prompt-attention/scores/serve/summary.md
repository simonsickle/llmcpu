# Scaling AVX-512 attention scores on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)

Both processes request the same wide products, key transpose, mask handling, maximum and softmax. B also requests scaling and zero-mask addition in registers on fully visible tiles. The AVX2 control disables AVX-512 and VNNI for both processes.

| Check | Requests per path | FP32 scores per path | Product A / B | Pack A / B | Mask A / B | Maximum A / B | Softmax A / B | Fused scores A / B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/score107-mapped-check.json.gz) | 3 | 1,823,232 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 |
| [AVX2 control](raw/score107-mapped-avx2-check.json.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Each marker counts first use per process. All score digests, prompt IDs, generated IDs, text, stop conditions and prompt work matched the [reduction comparison](../../reductions/both/serve/summary.md) and its four predecessors at the same CPU setting.
