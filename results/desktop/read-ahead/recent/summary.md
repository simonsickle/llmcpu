# GPT-OSS 20B and consecutive expert selections

[Method](README.md) · [Statistics](captures.json) · [Build](build.json) · [Native controls](native.log)

[Scored launches](raw/recent151-check.json.gz) · [Console](raw/recent151-check.log.gz)

All three modes matched the historical input and output ID hashes. Each mode matched all 3,217,408 FP32 vocabulary scores across two eight-token responses. The first request began with the model file outside the Linux page cache. The same server then repeated it without prompt reuse or another eviction.

Observe checks every candidate and counts a miss when a window needed advice. Active skips those checks, so its misses are unknown. The layer control checks every window without tracking candidates.

| Mode | Interval | Steps with candidates | Candidate windows / all | Candidate MiB | Skipped checks | Observer misses | Hinted MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| layer | First token | — | — | — | 0 | — | 1,191.0 |
| layer | First decode | — | — | — | 0 | — | 2,440.8 |
| layer | Repeat first token | — | — | — | 0 | — | 0.0 |
| layer | Repeat decode | — | — | — | 0 | — | 0.0 |
| observe | First token | 0/1 | 0/825 | 0.0 | 0 | 0 | 1,191.0 |
| observe | First decode | 0/7 | 0/5,856 | 0.0 | 0 | 0 | 2,440.8 |
| observe | Repeat first token | 0/1 | 0/825 | 0.0 | 0 | 0 | 0.0 |
| observe | Repeat decode | 7/7 | 3,072/5,856 | 4,412.4 | 0 | 0 | 0.0 |
| active | First token | 0/1 | 0/825 | 0.0 | 0 | — | 1,191.0 |
| active | First decode | 0/7 | 0/5,856 | 0.0 | 0 | — | 2,440.8 |
| active | Repeat first token | 0/1 | 0/825 | 0.0 | 0 | — | 0.0 |
| active | Repeat decode | 7/7 | 3,072/5,856 | 4,412.4 | 3,072 | — | 0.0 |

Timing requires at least 1,269,043,200 candidate bytes spread over at least three of the seven repeat decode steps in both observe and active. Observe must see no missed candidate on that request. Active must bypass at least one check. The candidate volume counts selected expert bytes, without page padding. Hint payloads do not measure storage traffic.

**The gate opened.** All six timing pairs count. Repeat decode skipped 3072, 3072, 3072, 3072, 3072, 3072 residency checks in the six active launches, in order.

[Paired timings](raw/recent151-time.json.gz) · [Console](raw/recent151-time.log.gz)

A uses ordinary layer reads. B uses recent selections. Times are independent medians in seconds. Ratios divide A by B, so values above one favor B. The primary interval runs from receipt of the first token through receipt of the eighth on the repeat request.

| Interval | A s | B s | Paired median | B wins | A first | B first | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat, tokens 1 to 8 | 0.655 | 0.680 | 0.949× | 2/6 | 0.964× | 0.933× | 0.904× |
| First, tokens 1 to 8 | 1.546 | 1.459 | 1.095× | 4/6 | 1.046× | 1.143× | 1.050× |
| Launch to first token | 1.761 | 1.803 | 0.901× | 2/6 | 0.980× | 0.821× | 1.102× |
| Launch to completion | 3.227 | 3.430 | 0.919× | 2/6 | 0.927× | 0.911× | 1.079× |
| First request | 2.221 | 2.338 | 0.930× | 2/6 | 0.889× | 0.972× | 0.976× |
| Repeat request | 0.752 | 0.882 | 0.940× | 1/6 | 0.959× | 0.937× | 0.877× |

Repeat decode ratios in pair order were 0.673×, 0.933×, 1.009×, 0.964×, 1.063×, 0.925×.

| Median process counters | A | B |
| --- | ---: | ---: |
| Launch to first completion, MiB read | 5109.9 | 5109.9 |
| Launch to first completion, major faults | 95.0 | 111.0 |
| Repeat, MiB read | 0.0 | 0.0 |
| Repeat, major faults | 0.0 | 0.0 |

The process counters include other files read by the server. Host storage caches can remain warm. These samples cover one raw input and one Linux machine.
