# Qwen3 4B paired attention beyond 4,096 keys

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

A uses paired attention up to 4,096 keys. B allows pairing through 8,192 keys. Both use the same mapped Q4_K_M weights and three Linux workers.

[Score proof](raw/long158-check.json.gz) · [Log](raw/long158-check.log.gz)

All five requests per setting matched on output IDs, text and full vocabulary digests. Each row below counts work for one setting. Cached positions include repeated prompts.

| Phase | Requests | Prompt IDs evaluated | Cached IDs | Generated IDs | FP32 values checked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Score check | 5 | 7,427 | 19,200 | 85 | 12,914,560 |
