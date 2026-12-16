# Qwen3 0.6B launcher results

[Method](README.md) · [Manual switches](../../long/chat/README.md) · [Linux server](../build.json)

Each row compares ordinary chat with the same command plus `--tuned-ops`. The two launches agreed on the answer bytes, finish reason and token counts. The last comparison uses the earlier manual command’s visible output.

| CPU dispatch | Prompt IDs | Generated IDs | Preset markers | Answer | Matches manual | Transcript |
| --- | ---: | ---: | ---: | --- | --- | --- |
| [Automatic](raw/tune96-chat-cache.json.gz) | 5,242 | 4 | 3 | <code>&quot;50%&quot;</code> | Yes | [Log](raw/tune96-chat-cache.log.gz) |
| [AVX2 fallback](raw/tune96-chat-cache-avx2.json.gz) | 5,242 | 4 | 0 | <code>&quot;50%&quot;</code> | Yes | [Log](raw/tune96-chat-cache-avx2.log.gz) |
