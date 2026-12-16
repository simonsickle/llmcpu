# Qwen3 0.6B prompt attention on Linux

[Method](README.md) · [Capture identities](captures.json) · [Graph builds](../graphs/graphs.md)

Each build ran two servers. A used ordinary attention. B requested the three prompt optimizations. Counts of requests and FP32 scores are per server. The last three columns count first-use markers in A / B.

| Linux server | Transcript | Requests | FP32 scores | Products | Key packing | Uniform masks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [GCC](raw/win100-normal-check.json.gz) | [Log](raw/win100-normal-check.log.gz) | 3 | 1,823,232 | 0 / 1 | 0 / 1 | 0 / 1 |
| [Microsoft x64 functions](raw/win100-external-check.json.gz) | [Log](raw/win100-external-check.log.gz) | 3 | 1,823,232 | 0 / 1 | 0 / 1 | 0 / 1 |
| [Restricted GCC](raw/win100-restricted-check.json.gz) | [Log](raw/win100-restricted-check.log.gz) | 3 | 1,823,232 | 0 / 0 | 0 / 0 | 0 / 0 |

Every listed capture matched both [earlier controls](../../mask/rows/serve/summary.md) on prompt IDs, model work, complete score digests, generated IDs, text and stop conditions. Native Windows execution and throughput remain unmeasured.
