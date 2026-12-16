# Qwen3 grouped attention by worker count

[Method and commands](README.md) · [Build and captures](manifest.json) · [Every ratio](summary.json)

The baseline is default CPU attention at the same placement. The candidate groups pairs of query heads and uses AVX-512 for both inner loops. The comparison forces this path directly in the model graph. The server has its own selection rules.

| Workers | CPU IDs | Prompt IDs | Local FP32 per arm | Against b13171 |
| ---: | --- | --- | ---: | ---: |
| [1](raw/kvmulti73-1-check.json.gz) | 0 | 2,048 and 3,584 | 5,165,824 | 4,861,952 |
| [2](raw/kvmulti73-2-check.json.gz) | 0,2 | 2,048 and 3,584 | 5,165,824 | 4,861,952 |
| [4](raw/kvmulti73-4-check.json.gz) | 0,2,3,4 | 2,048 and 3,584 | 5,165,824 | 4,861,952 |

The local comparison covers each final prompt vector and all 16 continuation vectors. The independent checker consumes the same token history and compares all 16 continuation vectors. Each row uses a separate upstream replay at the indicated worker count.
