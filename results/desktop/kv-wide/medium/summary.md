# Qwen3 0.6B paired attention from 1,025 keys

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

A starts pairing at 2,049 keys. B starts at 1,025 keys. Both use the same mapped Q8_0 weights and three Linux workers.

[Score proof](raw/mid204-check.json.gz) · [Log](raw/mid204-check.log.gz)

All seven requests per setting matched on output IDs, text and full vocabulary digests. Each row below counts work for one setting. Cached positions include repeated prompts.

| Phase | Requests | Prompt IDs evaluated | Cached IDs | Generated IDs | FP32 values checked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Score check | 7 | 2,053 | 7,680 | 224 | 34,033,664 |
