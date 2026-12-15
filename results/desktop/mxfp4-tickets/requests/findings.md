# Verified GPT-OSS requests

[Configuration and controls](README.md) · [Original build](build.json) · [Per-pair ratios and fingerprints](manifest.json)

## Score checks

Every committed vocabulary row and delivered ID matched direct generation. The response text digests matched across arms. A row holds 201,088 FP32 values. Discarded values are compared across lookup arms only.

| Case | Prompt IDs | New IDs | Arms | Offered | Accepted | Lookup calls | Committed FP32 per arm | Discarded per lookup arm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [database pilot](raw/mxexact54-v2-smoke.json) | 32 | 10 | direct, 0, 64 | 4 | 4 | 6 | 2,010,880 | 0 |
| [database](raw/mxexact54-v2-scores-database.json) | 32 | 64 | direct, 0, 64, 160, 480 | 4 | 4 | 60 | 12,869,632 | 0 |
| [weather](raw/mxexact54-v2-scores-weather.json) | 10 | 64 | direct, 0, 64, 160, 480 | 14 | 14 | 50 | 12,869,632 | 0 |
| [merge](raw/mxexact54-v2-scores-merge.json) | 19 | 96 | direct, 0, 64, 160, 480 | 8 | 4 | 92 | 19,304,448 | 804,352 |

Calls include prefill. Direct uses one call per new ID. Lookup saves one call per accepted proposal. Every lookup process also checks rollback with one extra two-zero startup call. The database pilot overlaps the first ten database outputs.

No paired request timing has been archived. The score checks enable instrumentation inside the server and give no estimate of speed.
