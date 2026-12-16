# GPT-OSS final-channel checks

[Method](README.md) · [Record hashes and counts](manifest.json) · [Frozen verifier](driver/protocol.py)

Fresh and reuse columns count evaluated prompt IDs. Each policy starts its own server. The FP32 column counts one full vocabulary per generated position, including each first decision. The facts column excludes the intentional one-token limit and counts repeated questions.

| Score run | Requests | Fresh | Reuse | Generated IDs | FP32 per policy | Complete | Null at limit | Facts matched | Console |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [smoke](raw/smoke.json.gz) | 2 | 194 | 194 | 3 | 603,264 | 1 | 1 | 1/1 | [Log](raw/smoke.log) |
| [complete](raw/complete.json.gz) | 9 | 4,187 | 1,627 | 20 | 4,021,760 | 8 | 1 | 7/8 | [Log](raw/complete.log) |

[Ordinary CLI](raw/replay.json.gz) · [Console](raw/replay.log)

Both commands matched all 9 JSON Lines in order and the whole output stream. Its SHA-256 is `cbeaab9b2388541e7d1339e25768d358a3f105c723b453fda462856c39b4e312`.
