# Four-head AVX-512 attention on Qwen3 4B

[Method and reproduction](README.md) · [Artifact identities](manifest.json)

The native guard matched 149,760 partial values per arm over 36 worker chunks, including all-masked ranges and masked KV rows filled with NaNs. Ten negative settings declined the experiment.

## Integrated score comparisons

| Capture | Prefix IDs | FP32 per arm | b13171 FP32 | Reference |
| --- | --- | ---: | ---: | --- |
| [kvquad73-check](raw/kvquad73-check.json.gz) | 2,048 and 3,584 | 5,165,824 | 4,861,952 | [Earlier proof](raw/primary.json.gz) |

The local count includes one shared final prompt vector per length. The independent reference covers all 16 following full-vocabulary vectors.
