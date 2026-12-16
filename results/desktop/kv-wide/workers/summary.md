# Qwen3 grouped attention by worker count

[Method and commands](README.md) · [Build and captures](manifest.json) · [Every ratio](summary.json)

The baseline is default CPU attention at the same placement. The candidate groups pairs of query heads and uses AVX-512 for both inner loops. The comparison forces this path directly in the model graph. The server has its own selection rules.

| Workers | CPU IDs | Prompt IDs | Local FP32 per arm | Against b13171 |
| ---: | --- | --- | ---: | ---: |
| [1](raw/kvmulti73-1-check.json.gz) | 0 | 2,048 and 3,584 | 5,165,824 | 4,861,952 |
| [2](raw/kvmulti73-2-check.json.gz) | 0,2 | 2,048 and 3,584 | 5,165,824 | 4,861,952 |
| [4](raw/kvmulti73-4-check.json.gz) | 0,2,3,4 | 2,048 and 3,584 | 5,165,824 | 4,861,952 |

The local comparison covers each final prompt vector and all 16 continuation vectors. The independent checker consumes the same token history and compares all 16 continuation vectors. Each row uses a separate upstream replay at the indicated worker count.

## Warm one-token graph times

Each arm runs 16 consecutive steps per trial. Times are medians of eight per-trial means. Each speed ratio divides the default time by the grouped time within a pair. Values above one favor grouped attention. Each order split includes four pairs.

| Workers | Prefix | Default ms | Grouped ms | Median ratio | Wins | Default first | Grouped first | Total ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](raw/kvmulti73-1-time.json.gz) | 2,048 | 82.177 | 73.260 | 1.1125× | [8/8](raw/kvmulti73-1-time.log) | 1.0867× | 1.1237× | 1.1151× |
| [1](raw/kvmulti73-1-time.json.gz) | 3,584 | 128.419 | 103.014 | 1.2523× | [8/8](raw/kvmulti73-1-time.log) | 1.2615× | 1.2523× | 1.2596× |
| [2](raw/kvmulti73-2-time.json.gz) | 2,048 | 45.516 | 41.108 | 1.1054× | [8/8](raw/kvmulti73-2-time.log) | 1.0903× | 1.1395× | 1.0993× |
| [2](raw/kvmulti73-2-time.json.gz) | 3,584 | 69.353 | 58.594 | 1.1368× | [6/8](raw/kvmulti73-2-time.log) | 1.0312× | 1.2276× | 1.1042× |
| [4](raw/kvmulti73-4-time.json.gz) | 2,048 | 41.134 | 34.939 | 1.1711× | [8/8](raw/kvmulti73-4-time.log) | 1.1711× | 1.1697× | 1.1554× |
| [4](raw/kvmulti73-4-time.json.gz) | 3,584 | 46.513 | 38.758 | 1.1841× | [6/8](raw/kvmulti73-4-time.log) | 1.1791× | 1.1841× | 1.1933× |

The trials share one prefix history per length. They exclude prefill, input tokenization, process startup, checking, sampling and output delivery.
