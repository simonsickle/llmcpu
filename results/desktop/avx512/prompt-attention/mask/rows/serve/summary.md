# Combined AVX-512 prefill on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)

A uses ordinary attention. B requests tiled products, packed keys and uniform mask handling. The candidate processes only valid query rows in the final partial tile. The AVX2 control disables wide execution on both servers.

| Check | Requests per path | FP32 values per path | Tile markers A / B | Pack markers A / B | Mask markers A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/rows98-mapped-check.json.gz) | 3 | 1,823,232 | 0 / 1 | 0 / 1 | 0 / 1 |
| [AVX2 control](raw/rows98-mapped-avx2-check.json.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 |

Each marker reports first use in a process. Every check matched the earlier [tiled products](../../../serve/summary.md), [key packing](../../../pack/serve/summary.md) and [mask](../../serve/summary.md) runs at the same dispatch setting. The checks compare all score-vector digests, prompt IDs, generated IDs, text, stop reasons and cached work.
