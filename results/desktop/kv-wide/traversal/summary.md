# Qwen3 0.6B cache traversal with AVX-512

[Method](README.md) · [Record digests and ratios](manifest.json) · [Score comparison](raw/kvstride80-check.json.gz) · [Console](raw/kvstride80-check.log)

Original uses production two-head AVX-512 attention. Heads checks the mask once. Blocks also interchanges the worker’s block and head-pair loops. All three run the same score and value kernels.

| Prefix | Output positions | FP32 per arm | Linked to b13171 | Worker chunks per continuation |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 17 | 2,582,912 | 2,430,976 | 84 |
| 3,584 | 17 | 2,582,912 | 2,430,976 | 84 |

Each prefix includes the last prompt score and 16 continuation scores. The [earlier check](../raw/kvbench65-check-qwen3-0.6b.json.gz) supplies the independent continuation comparison at the same position and worker count.
