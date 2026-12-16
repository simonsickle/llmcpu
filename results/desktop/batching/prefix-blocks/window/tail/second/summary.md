# Time to each answer with the second answer protected

[Score checks and scheduler](README.md) · [Report hashes](manifest.json) · [Table verifier](../timing.py)

Each model receives the same eight raw questions in four pairs of fresh launches. A uses `--prefix-window 8`, filling the window. B uses `--prefix-window 16` and sees the input pipe close after question eight. Both use one server slot and three CPU workers. The order is AB, BA, BA, AB. Every launch must deliver exactly the natural-stop output bytes from its model’s score check.

Each clock starts before launching the Python client. Whole command includes setup, loading, inference, output and shutdown. The time for an answer ends on the first pipe read containing its complete line, so several answers can share a timestamp. The collector hashes the model and executable before each timed launch, which can warm the filesystem cache.

A and B are separate medians in seconds. The ratio and seconds saved are medians of the four paired A/B ratios and A minus B differences. Above one favors B. Each order column covers two pairs. A tie counts as zero wins. This small trial measures one ordering of these questions.

## granite-moe

[Original timing report](raw/tail63-second-time-granite-moe.json.gz) · [Console](raw/tail63-second-time-granite-moe.log)

| Completion | A s | B s | Paired ratio | Seconds saved | B wins | A first | B first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole command | 14.976 | 14.050 | 1.091× | +1.253 | 3/4 | 1.019× | 1.091× |
| Answer 1 | 3.882 | 3.717 | 1.137× | +0.465 | 3/4 | 1.009× | 1.137× |
| Answer 2 | 13.300 | 8.097 | 1.713× | +5.630 | 4/4 | 1.560× | 1.734× |
| Answer 3 | 13.300 | 12.970 | 1.060× | +0.754 | 3/4 | 0.980× | 1.060× |
| Answer 4 | 13.300 | 12.970 | 1.060× | +0.754 | 3/4 | 0.980× | 1.060× |
| Answer 5 | 14.138 | 12.970 | 1.127× | +1.591 | 3/4 | 1.034× | 1.127× |
| Answer 6 | 14.138 | 13.983 | 1.034× | +0.463 | 3/4 | 0.966× | 1.034× |
| Answer 7 | 14.138 | 13.983 | 1.034× | +0.463 | 3/4 | 0.966× | 1.034× |
| Answer 8 | 14.928 | 13.983 | 1.092× | +1.253 | 3/4 | 1.020× | 1.092× |

In launch order the whole-command ratios were 1.107×, 1.096×, 1.086×, 0.930×. For the second answer they were 1.714×, 1.712×, 1.757×, 1.405×.

## qwen3-0.6b

[Original timing report](raw/tail63-second-time-qwen3-0.6b.json.gz) · [Console](raw/tail63-second-time-qwen3-0.6b.log)

| Completion | A s | B s | Paired ratio | Seconds saved | B wins | A first | B first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole command | 19.579 | 18.860 | 1.009× | +0.151 | 2/4 | 1.009× | 1.017× |
| Answer 1 | 5.711 | 5.731 | 1.005× | +0.027 | 2/4 | 0.970× | 1.005× |
| Answer 2 | 17.931 | 11.589 | 1.504× | +5.765 | 4/4 | 1.472× | 1.527× |
| Answer 3 | 17.931 | 17.931 | 0.963× | -0.708 | 2/4 | 0.963× | 0.977× |
| Answer 4 | 17.931 | 17.931 | 0.963× | -0.708 | 2/4 | 0.963× | 0.977× |
| Answer 5 | 18.739 | 17.931 | 1.007× | +0.143 | 2/4 | 1.006× | 1.026× |
| Answer 6 | 18.739 | 18.695 | 0.969× | -0.610 | 2/4 | 0.969× | 0.984× |
| Answer 7 | 18.739 | 18.695 | 0.969× | -0.610 | 2/4 | 0.969× | 0.984× |
| Answer 8 | 19.451 | 18.695 | 1.006× | +0.103 | 2/4 | 1.006× | 1.023× |

In launch order the whole-command ratios were 1.044×, 0.954×, 1.081×, 0.973×. For the second answer they were 1.547×, 1.460×, 1.593×, 1.397×.

## Verify offline

Run these commands in this directory with the adjacent study files present.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS archive.py
python3 -BS ../timing.py --second
~~~
