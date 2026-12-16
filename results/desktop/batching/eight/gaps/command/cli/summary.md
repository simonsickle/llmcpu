# Complete command times for 32 independent chats

[Method](README.md) · [Statistics](captures.json) · [Scored build](../launch.sha256)

Each model returned the same 32 ordered JSON Lines on one slot, eight slots and eight slots with indexed attention. Every command requesting indexed attention reported using it. The remaining responses after natural stops hit their individual output limits.

| Model | Prompt tokens | Generated tokens | Natural stops | Serial and parallel checks |
| --- | ---: | ---: | ---: | --- |
| granite-moe | 687 | 309 | 14/32 | [Report](raw/cli140-granite-check.json.gz) · [Log](raw/cli140-granite-check.log.gz) |
| qwen3-0.6b | 764 | 336 | 14/32 | [Report](raw/cli140-q3-check.json.gz) · [Log](raw/cli140-q3-check.log.gz) |

A uses the ordinary eight slots. B adds indexed attention. Both times start before the client launches. A and B columns give separate medians. The paired ratio is the median of each A time divided by its B time. Above one favors B. The order columns split the pairs by which ran first. Overall divides the sums of the four times.

## granite-moe

[Report](raw/cli140-granite-time.json.gz) · [Log](raw/cli140-granite-time.log.gz)

| End point | A s | B s | Paired ratio | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First complete answer | 1.162 | 1.086 | 1.101× | 3/4 | 1.498× | 1.044× | 1.270× |
| Last complete answer | 5.632 | 4.461 | 1.211× | 4/4 | 1.211× | 1.177× | 1.195× |
| Process exit | 5.739 | 4.567 | 1.212× | 4/4 | 1.212× | 1.178× | 1.197× |

Process exit ratios in pair order were 1.193×, 1.066×, 1.291×, 1.231×.

## qwen3-0.6b

[Report](raw/cli140-q3-time.json.gz) · [Log](raw/cli140-q3-time.log.gz)

| End point | A s | B s | Paired ratio | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First complete answer | 1.166 | 1.152 | 1.171× | 3/4 | 1.171× | 0.902× | 0.979× |
| Last complete answer | 7.380 | 7.300 | 1.054× | 3/4 | 1.096× | 0.954× | 1.018× |
| Process exit | 7.514 | 7.433 | 1.049× | 3/4 | 1.091× | 0.955× | 1.017× |

Process exit ratios in pair order were 1.136×, 0.859×, 1.051×, 1.046×.
