# AVX-512 masks on Qwen3 0.6B

[Method](README.md) · [Native build](../build.json) · [Capture hashes](captures.json)

Both servers request AVX-512 attention products and key packing. Only B requests the additional mask path. The AVX2 control disables wide execution on both servers.

| Check | Requests per path | FP32 values per path | Tile markers A / B | Pack markers A / B | Mask markers A / B |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/mask98-mapped-check.json.gz) | 3 | 1,823,232 | 1 / 1 | 1 / 1 | 0 / 1 |
| [AVX2 control](raw/mask98-mapped-avx2-check.json.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 |

Each marker reports first use in a process. Every check matched the earlier [tiled products](../../serve/summary.md) and [key packing](../../pack/serve/summary.md) runs at the same dispatch setting. The checks compare all score-vector digests, prompt IDs, generated IDs, text, stop reasons and cached work.
