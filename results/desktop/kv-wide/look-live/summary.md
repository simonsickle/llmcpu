# Qwen3 0.6B with AVX-512 key packing and prefetch

[Method](README.md) · [Record digests and ratios](manifest.json) · [Score comparison](raw/kvlook86-live-check.json.gz) · [Console](raw/kvlook86-live-check.log)

A uses the original two-head helper. B packs two keys in the score reduction. C combines packing with key and value prefetch eight positions ahead. D uses prefetch alone. All four use the same grouped loop and b13171 partial reducer.

| Prefix | Output positions | FP32 values per arm | Linked to b13171 | Worker chunks per continuation |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 17 | 2,582,912 | 2,430,976 | 84 |
| 3,584 | 17 | 2,582,912 | 2,430,976 | 84 |

Each prefix includes the last prompt score and 16 continuation scores. The [earlier check](../raw/kvbench65-check-qwen3-0.6b.json.gz) supplies the independent continuation comparison at the same position and worker count.
