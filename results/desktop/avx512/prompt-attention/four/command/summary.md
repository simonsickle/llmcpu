# Qwen3 4B with packed prompt attention

[Method](README.md) · [Capture hashes](captures.json) · [Source change](release.patch.gz)

Both commands use mapped Q4_K_M weights and paired decoding with prefetch. A selects the decode operations manually. B uses the candidate preset and also enables wide prompt products, transposed keys and uniform mask shortcuts. Each command processed 3,264 uncached prompt tokens and produced eight tokens. Each returned `oak, ash, birch`.

[Command check](raw/q4chat104-check.json.gz) · [Console](raw/q4chat104-check.log.gz)

[Four timed pairs](raw/q4chat104-time.json.gz) · [Console](raw/q4chat104-time.log.gz)

Times are separate medians in milliseconds. Each paired ratio divides A by B in the same round. Above one favors B. AB and BA are the median ratios in each launch order. Combined divides the two total times. The check pair is excluded.

| Interval | A ms | B ms | Paired median | B wins | AB | BA | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Launch to process exit | 69335.01 | 55937.42 | 1.2484× | 4/4 | 1.2018× | 1.3081× | 1.2552× |
| Launch to first stdout byte | 68218.01 | 54753.64 | 1.2530× | 4/4 | 1.2066× | 1.3157× | 1.2615× |
| Server prompt processing | 67298.41 | 54295.18 | 1.2472× | 4/4 | 1.2019× | 1.3054× | 1.2541× |
| Request to first output event | 67311.95 | 54302.81 | 1.2472× | 4/4 | 1.2020× | 1.3055× | 1.2542× |
| Request to first visible event | 67311.95 | 54302.81 | 1.2472× | 4/4 | 1.2020× | 1.3055× | 1.2542× |

Every invocation starts a new server. Only the launch intervals include setup. The file cache can retain model pages.
