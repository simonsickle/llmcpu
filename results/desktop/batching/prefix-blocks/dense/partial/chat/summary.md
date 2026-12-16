# Shared directory chat with partial prompt reuse

[Method](README.md) · [Measurements](captures.json) · [Source and server](../launch.sha256)

Both commands produced identical JSON Lines output on each listed model. Only the second question reused input. Evaluated counts cover all four prompts.

| Model | Evaluated with blocks | Evaluated with partial reuse | Saved IDs | Natural stops | Exact answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| [qwen2.5-1.5b](raw/chat121-q2-check.json.gz) · [Log](raw/chat121-q2-check.log.gz) | 1,752 | 1,592 | 160 | 4/4 | 4/4 |
| [qwen3-4b](raw/chat121-q3-check.json.gz) · [Log](raw/chat121-q3-check.log.gz) | 1,668 | 1,540 | 128 | 4/4 | 4/4 |
