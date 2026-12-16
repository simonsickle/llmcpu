# Qwen3 0.6B cache traversal with AVX-512

[Method](README.md) · [Record digests and ratios](manifest.json) · [Score comparison](raw/kvstride84-check.json.gz) · [Console](raw/kvstride84-check.log)

Original uses production two-head AVX-512 attention. Heads checks the mask once. Blocks also interchanges the worker’s block and head-pair loops. All three run the same score and value kernels.

| Prefix | Output positions | FP32 per arm | Linked to b13171 | Worker chunks per continuation |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 17 | 2,582,912 | 2,430,976 | 84 |
| 3,584 | 17 | 2,582,912 | 2,430,976 | 84 |

Each prefix includes the last prompt score and 16 continuation scores. The [earlier check](../raw/kvbench65-check-qwen3-0.6b.json.gz) supplies the independent continuation comparison at the same position and worker count.

[Timing record](raw/kvstride84-time.json.gz) · [Console](raw/kvstride84-time.log)

The first two time columns give the median milliseconds per token over 12 rotations. Each paired ratio divides the total for the first arm by the total for the second within the same rotation. A win means the second arm finished sooner. The last two columns split the median by which arm ran earlier.

## Elapsed time

| Prefix | First | Second | First ms | Second ms | Paired | Wins | MAD | First earlier | Second earlier |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | Original | Blocks | 33.931 | 35.621 | 0.9793× | 4/12 | 0.0758 | 0.9805× | 0.9730× |
| 2,048 | Heads | Blocks | 35.699 | 35.621 | 0.9725× | 5/12 | 0.0480 | 0.9310× | 1.0113× |
| 2,048 | Original | Heads | 33.931 | 35.699 | 0.9785× | 6/12 | 0.0798 | 0.9018× | 1.0397× |
| 3,584 | Original | Blocks | 40.680 | 41.814 | 1.0100× | 6/12 | 0.0327 | 1.0100× | 1.0206× |
| 3,584 | Heads | Blocks | 43.419 | 41.814 | 1.0096× | 7/12 | 0.0443 | 1.0203× | 1.0000× |
| 3,584 | Original | Heads | 40.680 | 43.419 | 0.9977× | 5/12 | 0.0536 | 1.0145× | 0.9724× |

## Process CPU time

| Prefix | First | Second | First ms | Second ms | Paired | Wins | MAD | First earlier | Second earlier |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | Original | Blocks | 100.793 | 106.281 | 0.9764× | 4/12 | 0.0761 | 0.9764× | 0.9739× |
| 2,048 | Heads | Blocks | 106.573 | 106.281 | 0.9734× | 5/12 | 0.0482 | 0.9334× | 1.0169× |
| 2,048 | Original | Heads | 100.793 | 106.573 | 0.9776× | 6/12 | 0.0806 | 0.9017× | 1.0387× |
| 3,584 | Original | Blocks | 121.494 | 124.609 | 1.0075× | 6/12 | 0.0331 | 1.0075× | 1.0208× |
| 3,584 | Heads | Blocks | 129.479 | 124.609 | 1.0116× | 7/12 | 0.0448 | 1.0211× | 0.9969× |
| 3,584 | Original | Heads | 121.494 | 129.479 | 1.0024× | 6/12 | 0.0525 | 1.0176× | 0.9749× |

These intervals cover synchronized single-token graphs in an existing model context. They exclude prompt processing and server overhead.
