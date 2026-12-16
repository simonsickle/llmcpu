# Selected expert reads for a GPT-OSS 20B queue

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

[Score check](raw/oss132-check.json.gz) · [Log](raw/oss132-check.log.gz)

All four settings produced the same final answers (4, 2, 5, 7). The full vocabulary hashes matched across 72 sampled decisions, covering 14,478,336 FP32 scores per setting. The template date was 2026-12-16. No prompts had an identical history in the [earlier check](../integrated/summary.md).

Prefix reuse reduced prompt evaluation from 1,102 to 590 tokens. The first two questions received no credit. The next two reused 256 tokens each. With reuse enabled, the tuned reader covered all 73 graphs.
