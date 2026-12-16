# Four-head AVX-512 attention on Qwen3 4B

[Method and reproduction](README.md) · [Artifact identities](manifest.json)

The native guard matched 149,760 partial values per arm over 36 worker chunks, including all-masked ranges and masked KV rows filled with NaNs. Ten negative settings declined the experiment.

## Integrated score comparisons

| Capture | Prefix IDs | FP32 per arm | b13171 FP32 | Reference |
| --- | --- | ---: | ---: | --- |
| [kvquad73-check](raw/kvquad73-check.json.gz) | 2,048 and 3,584 | 5,165,824 | 4,861,952 | [Earlier proof](raw/primary.json.gz) |

The local count includes one shared final prompt vector per length. The independent reference covers all 16 following full-vocabulary vectors.

## Model execution per singleton

Milliseconds are medians of per-trial means. Ratios compare times within triplets. A ratio above one favors the four-head candidate. The two order columns give the plain-first and four-head-first median ratios for the plain comparison.

| Log | Prefix | Plain ms | Pair ms | Four ms | Plain / four | Wins | Plain first | Four first | Pair / four | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [kvquad73-time](raw/kvquad73-time.log) | 2,048 | 114.880 | 94.684 | 97.376 | 1.1538× | 9/12 | 1.1499× | 1.1582× | 1.0094× | 7/12 |
| [kvquad73-time](raw/kvquad73-time.log) | 3,584 | 133.855 | 109.843 | 109.999 | 1.2206× | 12/12 | 1.2499× | 1.1983× | 1.0354× | 7/12 |

Each log also includes CPU time, both order splits and combined ratios. The process was warm. Prompt work, startup, checking and delivery lie outside these intervals.
