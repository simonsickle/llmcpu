# Complete command times for 32 independent chats

[Method](README.md) · [Statistics](captures.json) · [Scored build](../launch.sha256)

Each model returned the same 32 ordered JSON Lines on one slot, eight slots and eight slots with indexed attention. Every command requesting indexed attention reported using it. The remaining responses after natural stops hit their individual output limits.

| Model | Prompt tokens | Generated tokens | Natural stops | Serial and parallel checks |
| --- | ---: | ---: | ---: | --- |
| granite-moe | 687 | 309 | 14/32 | [Report](raw/cli140-granite-check.json.gz) · [Log](raw/cli140-granite-check.log.gz) |
| qwen3-0.6b | 764 | 336 | 14/32 | [Report](raw/cli140-q3-check.json.gz) · [Log](raw/cli140-q3-check.log.gz) |
