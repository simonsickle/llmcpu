# Three chat questions about a six-branch directory

[Method](README.md) · [Measurements](captures.json) · [Source and server](../launch.sha256)

Both commands produced identical JSON Lines output on each listed model. The first request had an empty cache. Each follow-up reused at least 2,048 tokens. On Qwen3 4B the reuse command also requested tuned attention.

| Model | Evaluated from scratch | Evaluated with reuse | Saved IDs | Natural stops | Exact fields |
| --- | ---: | ---: | ---: | ---: | ---: |
| [qwen2.5-1.5b](raw/chat136-q2-check.json.gz) · [Log](raw/chat136-q2-check.log.gz) | 6,533 | 2,437 | 4,096 | 3/3 | 1/3 |
| [qwen3-4b](raw/chat136-q3-check.json.gz) · [Log](raw/chat136-q3-check.log.gz) | 6,470 | 2,374 | 4,096 | 3/3 | 2/3 |

A model can give the same incorrect answer in both modes. The final column compares the three trimmed fields with Paris, R201 and Kite. These checks measure prompt work and verify delivery. They do not measure elapsed time.
