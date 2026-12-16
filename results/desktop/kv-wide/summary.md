# Grouped KV results

[Method and replay](README.md) · [Original records](manifest.json) · [All ratios](summary.json)

## Byte comparisons

The local check compares the last prompt output and sixteen singleton decode vectors at each length. The independent b13171 checker replays the sixteen singleton inputs. The direct comparison checks both resident processes against the original local record.

| Model | Prompt lengths | Local FP32 values per path | Independent FP32 values | Direct FP32 per process |
|---|---|---:|---:|---:|
| [qwen3-0.6b](raw/kvbench65-check-qwen3-0.6b.json.gz) | 517, 2048, 3584 | 7,748,736 | 7,292,928 | [7,748,736](raw/kvdirect65-check-qwen3-0.6b.json.gz) |
| [qwen3-4b](raw/kvbench65-check-qwen3-4b.json.gz) | 517, 2048, 3584 | 7,748,736 | 7,292,928 | [7,748,736](raw/kvdirect65-check-qwen3-4b.json.gz) |

## Single-token decode time

Each pair replays the same sixteen token IDs. A ratio above one favors grouped AVX-512. The time columns show the median of the eight per-pass graph averages. The table also reports median paired ratios and their median absolute deviations (MAD). Order splits show the median when the named baseline or the new kernels ran first. CPU ratios use process time summed over all workers.

| Baseline | Model | Prefix | Base ms | Wide ms | Wall ratio | Wins | MAD | Base first | Wide first | CPU ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [Grouped F16C](raw/kvbench65-time-qwen3-0.6b.json.gz) | qwen3-0.6b | 517 | 28.800 | 25.905 | 1.1167× | 6/8 | 0.1086 | 1.0361× | 1.2593× | 1.1152× |
| [Grouped F16C](raw/kvbench65-time-qwen3-0.6b.json.gz) | qwen3-0.6b | 2,048 | 42.493 | 37.543 | 1.1319× | 7/8 | 0.0551 | 1.1788× | 1.0914× | 1.1309× |
| [Grouped F16C](raw/kvbench65-time-qwen3-0.6b.json.gz) | qwen3-0.6b | 3,584 | 59.476 | 49.621 | 1.2261× | 8/8 | 0.0092 | 1.2296× | 1.2070× | 1.2252× |
| [Default](raw/kvdirect65-time-qwen3-0.6b.json.gz) | qwen3-0.6b | 517 | 22.015 | 21.678 | 1.0457× | 6/8 | 0.0531 | 1.0825× | 1.0457× | 1.0428× |
| [Default](raw/kvdirect65-time-qwen3-0.6b.json.gz) | qwen3-0.6b | 2,048 | 43.475 | 39.137 | 1.1196× | 6/8 | 0.0930 | 1.1287× | 1.1196× | 1.1243× |
| [Default](raw/kvdirect65-time-qwen3-0.6b.json.gz) | qwen3-0.6b | 3,584 | 51.258 | 45.474 | 1.1563× | 7/8 | 0.0600 | 1.1251× | 1.1594× | 1.1567× |
| [Grouped F16C](raw/kvbench65-time-qwen3-4b.json.gz) | qwen3-4b | 517 | 74.985 | 66.889 | 1.1101× | 6/8 | 0.0584 | 1.1101× | 1.1048× | 1.1103× |
| [Grouped F16C](raw/kvbench65-time-qwen3-4b.json.gz) | qwen3-4b | 2,048 | 89.640 | 96.859 | 0.9657× | 4/8 | 0.1331 | 0.9657× | 1.0044× | 0.9679× |
| [Grouped F16C](raw/kvbench65-time-qwen3-4b.json.gz) | qwen3-4b | 3,584 | 112.197 | 117.110 | 0.9793× | 2/8 | 0.0386 | 0.9843× | 0.9623× | 0.9776× |
| [Default](raw/kvdirect65-time-qwen3-4b.json.gz) | qwen3-4b | 517 | 87.801 | 83.579 | 1.0643× | 6/8 | 0.1282 | 1.0549× | 1.1190× | 1.0644× |
| [Default](raw/kvdirect65-time-qwen3-4b.json.gz) | qwen3-4b | 2,048 | 111.839 | 84.581 | 1.3470× | 7/8 | 0.1216 | 1.3470× | 1.2995× | 1.3460× |
| [Default](raw/kvdirect65-time-qwen3-4b.json.gz) | qwen3-4b | 3,584 | 136.435 | 119.342 | 1.1656× | 8/8 | 0.0624 | 1.0911× | 1.1860× | 1.1668× |

The grouped F16C comparison switches kernels within one warmed process. The default comparison alternates two synchronized resident processes. Compare arms within the same row. The same implementation can have different absolute times in separate runs on this shared host.

These observations cover fixed histories and one three-worker placement. The measurements exclude model loading, prefill, token sampling and HTTP serving.
