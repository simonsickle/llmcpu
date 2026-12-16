# GPT-OSS down-projection diagnostics

[Protocol](README.md) · [Build identities](build.json) · [All captures](manifest.json)

Each request row describes the first graph of an eight-token answer. First-pair time covers the gate and up submissions together. Down time covers the last projection. Both clocks run on worker zero for eligible layers and include page checks. TTFT starts with the request after setup. The last column shows down time on the repeated prompt.

These times measure the cost of submitting advice. They cannot establish a speedup or how much work can overlap.

| Capture | Mode | Cache before launch | Eligible | Cold | Deferred | First pair ms | Down ms | Request TTFT ms | Down / TTFT | Repeat down ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [baseline-code](raw/demand75-baseline-code.json.gz) | observe | Dropped | 23 | 23 | 0 | 286.179 | 963.103 | 6228.11 | 15.464% | 1.362 |
| [baseline-short](raw/demand75-baseline-short.json.gz) | observe | Dropped | 16 | 16 | 0 | 156.036 | 111.794 | 1702.90 | 6.565% | 1.011 |
| [baseline-tiny](raw/demand75-baseline-tiny.json.gz) | observe | Dropped | 0 | 0 | 0 | 0.000 | 0.000 | 529.36 | 0.000% | 0.000 |
| [compare-code](raw/demand75-compare-code.json.gz) | observe | Dropped | 23 | 23 | 0 | 285.920 | 270.948 | 2468.30 | 10.977% | 1.817 |
| [compare-code](raw/demand75-compare-code.json.gz) | split | Dropped | 23 | 23 | 23 | 256.516 | 199.321 | 2086.21 | 9.554% | 1.461 |
| [compare-short](raw/demand75-compare-short.json.gz) | observe | Dropped | 16 | 16 | 0 | 165.380 | 122.962 | 1661.34 | 7.401% | 0.948 |
| [compare-short](raw/demand75-compare-short.json.gz) | split | Dropped | 16 | 16 | 16 | 191.571 | 105.815 | 1736.79 | 6.093% | 0.820 |
| [compare-tiny](raw/demand75-compare-tiny.json.gz) | observe | Dropped | 0 | 0 | 0 | 0.000 | 0.000 | 550.42 | 0.000% | 0.000 |
| [compare-tiny](raw/demand75-compare-tiny.json.gz) | split | Dropped | 0 | 0 | 0 | 0.000 | 0.000 | 835.69 | 0.000% | 0.000 |

## Full-vocabulary checks

Counts cover all checker graphs per arm. A zero in the last column means no deferred submission was observed.

| Capture | Mode | Cache | FP32 values | Eligible | Cold | Deferred |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [decode](raw/demand75-decode.json.gz) | observe | Dropped | 3,217,408 | 0 | 0 | 0 |
| [decode](raw/demand75-decode.json.gz) | split | Dropped | 3,217,408 | 0 | 0 | 0 |
| [full](raw/demand75-full.json.gz) | observe | Dropped | 91,696,128 | 59 | 59 | 0 |
| [full](raw/demand75-full.json.gz) | split | Dropped | 91,696,128 | 59 | 59 | 59 |

The ordinary reader in comparison and score runs has no diagnostic clocks. Only instrumented arms have rows above. Each [console log](raw/) is paired with its compressed JSON by exact basename.
