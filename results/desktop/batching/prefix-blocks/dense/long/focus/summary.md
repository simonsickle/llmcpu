# Selecting directory rows before inference

[Method](README.md) · [Statistics and answers](captures.json) · [New files](release.patch.gz) · [Launch hashes](launch.sha256)

The full and selected commands ask the same three questions. Only the amount of source text changes. Both commands enable prefix reuse. The extra set contains twelve other lookups using selected rows only.

| Model | Command | Prompt IDs | Generated IDs | Exact answers | Natural stops | Log |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| qwen2.5-1.5b | Full | 6,533 | 10 | 1/3 | 3/3 | [Report](raw/focus143-q2-check.json.gz) · [Console](raw/focus143-q2-check.log.gz) |
| qwen2.5-1.5b | Selected | 243 | 10 | 3/3 | 3/3 | [Report](raw/focus143-q2-check.json.gz) · [Console](raw/focus143-q2-check.log.gz) |
| qwen2.5-1.5b | Selected, extra questions | 961 | 48 | 9/12 | 12/12 | [Report](raw/focus143-q2-check.json.gz) · [Console](raw/focus143-q2-check.log.gz) |
| qwen3-4b | Full | 6,470 | 10 | 2/3 | 3/3 | [Report](raw/focus143-q3-check.json.gz) · [Console](raw/focus143-q3-check.log.gz) |
| qwen3-4b | Selected | 180 | 10 | 3/3 | 3/3 | [Report](raw/focus143-q3-check.json.gz) · [Console](raw/focus143-q3-check.log.gz) |
| qwen3-4b | Selected, extra questions | 709 | 42 | 12/12 | 12/12 | [Report](raw/focus143-q3-check.json.gz) · [Console](raw/focus143-q3-check.log.gz) |

Prompt IDs include cache hits. Each answer is compared with the exact requested CSV value after trimming outer whitespace. A changed prompt can change the generated answer or its length. This test makes no score equivalence claim.

## Answers to the original questions

| Model | Question | CSV value | Full | Selected |
| --- | --- | --- | --- | --- |
| qwen2.5-1.5b | What is the city for Amina East? | <code>Paris</code> | <code>Paris</code> | <code>Paris</code> |
| qwen2.5-1.5b | What is the desk for Willem Hill? | <code>R201</code> | <code>R117</code> | <code>R201</code> |
| qwen2.5-1.5b | What is the team for Clara Lake? | <code>Kite</code> | <code>Cedar</code> | <code>Kite</code> |
| qwen3-4b | What is the city for Amina East? | <code>Paris</code> | <code>Paris</code> | <code>Paris</code> |
| qwen3-4b | What is the desk for Willem Hill? | <code>R201</code> | <code>R187</code> | <code>R201</code> |
| qwen3-4b | What is the team for Clara Lake? | <code>Kite</code> | <code>Kite</code> | <code>Kite</code> |

## qwen2.5-1.5b

[Report](raw/focus143-q2-time.json.gz) · [Console](raw/focus143-q2-time.log.gz)

Each clock starts before preprocessing. The times are median seconds. Ratios divide full time by selected time, so values over one favor selection. Each order column gives the median ratio for its two pairs. Overall divides the two sums.

| Endpoint | Full s | Selected s | Median paired ratio | Selected wins | Full first | Selected first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First complete answer | 14.281 | 1.026 | 14.625× | 4/4 | 15.062× | 14.625× | 13.982× |
| Third complete answer | 17.459 | 2.301 | 7.976× | 4/4 | 7.433× | 7.990× | 7.566× |
| Exit | 17.563 | 2.410 | 7.623× | 4/4 | 7.090× | 7.623× | 7.233× |

Process exit ratios in launch order were 8.352×, 6.937×, 8.309×, 5.828×.

## qwen3-4b

[Report](raw/focus143-q3-time.json.gz) · [Console](raw/focus143-q3-time.log.gz)

Each clock starts before preprocessing. The times are median seconds. Ratios divide full time by selected time, so values over one favor selection. Each order column gives the median ratio for its two pairs. Overall divides the two sums.

| Endpoint | Full s | Selected s | Median paired ratio | Selected wins | Full first | Selected first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First complete answer | 35.659 | 2.355 | 14.935× | 4/4 | 14.553× | 16.948× | 15.467× |
| Third complete answer | 41.222 | 4.857 | 8.326× | 4/4 | 8.288× | 8.506× | 8.371× |
| Exit | 41.352 | 4.986 | 8.136× | 4/4 | 8.111× | 8.289× | 8.177× |

Process exit ratios in launch order were 7.792×, 8.734×, 7.843×, 8.429×.
