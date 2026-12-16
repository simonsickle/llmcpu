# Time to each answer with an unrestricted final window

[Score checks and scheduler](README.md) · [Report hashes](manifest.json) · [Table verifier](timing.py)

Each model receives the same eight raw questions in four pairs of fresh launches. A uses `--prefix-window 8`, filling the window. B uses `--prefix-window 16` and sees the input pipe close after question eight. Both use one server slot and three CPU workers. The order is AB, BA, BA, AB. Every launch must deliver exactly the natural-stop output bytes from its model’s score check.

Each clock starts before launching the Python client. Whole command includes setup, loading, inference, output and shutdown. The time for an answer ends on the first pipe read containing its complete line, so several answers can share a timestamp. The collector hashes the model and executable before each timed launch, which can warm the filesystem cache.

A and B are separate medians in seconds. The ratio and seconds saved are medians of the four paired A/B ratios and A minus B differences. Above one favors B. Each order column covers two pairs. A tie counts as zero wins. This small trial measures one ordering of these questions.

## granite-moe

[Original timing report](raw/tail63-time-granite-moe.json.gz) · [Console](raw/tail63-time-granite-moe.log)

| Completion | A s | B s | Paired ratio | Seconds saved | B wins | A first | B first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole command | 14.889 | 14.240 | 1.011× | +0.163 | 2/4 | 1.011× | 1.038× |
| Answer 1 | 3.884 | 3.742 | 1.006× | +0.026 | 2/4 | 0.916× | 1.062× |
| Answer 2 | 13.211 | 8.180 | 1.584× | +5.029 | 4/4 | 1.563× | 1.636× |
| Answer 3 | 13.211 | 13.219 | 0.980× | -0.260 | 1/4 | 0.969× | 0.996× |
| Answer 4 | 13.211 | 13.219 | 0.980× | -0.260 | 1/4 | 0.969× | 0.996× |
| Answer 5 | 14.056 | 13.219 | 1.039× | +0.513 | 4/4 | 1.029× | 1.055× |
| Answer 6 | 14.056 | 14.193 | 0.967× | -0.471 | 1/4 | 0.964× | 0.986× |
| Answer 7 | 14.056 | 14.193 | 0.967× | -0.471 | 1/4 | 0.964× | 0.986× |
| Answer 8 | 14.824 | 14.193 | 1.012× | +0.165 | 2/4 | 1.011× | 1.037× |

In launch order the whole-command ratios were 0.999×, 1.000×, 1.076×, 1.023×. For the second answer they were 1.492×, 1.535×, 1.737×, 1.634×.

## qwen3-0.6b

[Original timing report](raw/tail63-time-qwen3-0.6b.json.gz) · [Console](raw/tail63-time-qwen3-0.6b.log)

| Completion | A s | B s | Paired ratio | Seconds saved | B wins | A first | B first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole command | 18.186 | 19.068 | 0.979× | -0.398 | 1/4 | 0.991× | 0.979× |
| Answer 1 | 5.354 | 5.425 | 0.982× | -0.098 | 1/4 | 1.104× | 0.982× |
| Answer 2 | 16.713 | 11.186 | 1.524× | +5.741 | 4/4 | 1.533× | 1.524× |
| Answer 3 | 16.713 | 18.111 | 0.945× | -0.965 | 1/4 | 0.957× | 0.945× |
| Answer 4 | 16.713 | 18.111 | 0.945× | -0.965 | 1/4 | 0.957× | 0.945× |
| Answer 5 | 17.406 | 18.111 | 0.985× | -0.272 | 1/4 | 0.995× | 0.985× |
| Answer 6 | 17.406 | 18.940 | 0.942× | -1.073 | 1/4 | 0.954× | 0.942× |
| Answer 7 | 17.406 | 18.940 | 0.942× | -1.073 | 1/4 | 0.954× | 0.942× |
| Answer 8 | 18.083 | 18.940 | 0.979× | -0.396 | 1/4 | 0.992× | 0.979× |

In launch order the whole-command ratios were 1.066×, 0.976×, 0.981×, 0.917×. For the second answer they were 1.709×, 1.539×, 1.509×, 1.356×.

## Verify offline

Run these commands in this directory with the adjacent study files present.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS archive.py
python3 -BS timing.py
~~~
