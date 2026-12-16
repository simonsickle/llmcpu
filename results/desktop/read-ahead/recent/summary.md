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

**The gate opened.** The score checks establish eligibility. Timings are pending.
