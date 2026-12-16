# Selected expert reads for a GPT-OSS 20B queue

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

[Score check](raw/oss132-check.json.gz) · [Log](raw/oss132-check.log.gz)

All four settings produced the same final answers (4, 2, 5, 7). The full vocabulary hashes matched across 72 sampled decisions, covering 14,478,336 FP32 scores per setting. The template date was 2026-12-16. No prompts had an identical history in the [earlier check](../integrated/summary.md).

Prefix reuse reduced prompt evaluation from 1,102 to 590 tokens. The first two questions received no credit. The next two reused 256 tokens each. With reuse enabled, the tuned reader covered all 73 graphs.

## Four cold pairs

[Original timings](raw/oss132-time.json.gz) · [Log](raw/oss132-time.log.gz)

Both settings reuse prompt blocks. A uses ordinary mapped weights and B adds the selected expert reader. Times are independent medians in seconds. Ratios above one favor B. AB and BA split median paired ratios by order. The first answer includes server startup. The directory and follow-up rows show additional time after the preceding answer. Last line covers all four answers from launch.

| Interval | A s | B s | Median paired A/B | B wins | AB | BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First answer | 9.479 | 7.663 | 1.223× | 3/4 | 1.387× | 1.025× |
| First directory question | 12.646 | 11.555 | 1.082× | 4/4 | 1.131× | 1.082× |
| Two follow-ups | 12.230 | 7.768 | 1.641× | 4/4 | 1.453× | 1.641× |
| Last line | 34.107 | 27.409 | 1.222× | 4/4 | 1.295× | 1.216× |
| Whole queue including shutdown | 34.372 | 27.776 | 1.215× | 4/4 | 1.288× | 1.210× |

In launch order the whole queue ratios were 1.441×, 1.125×, 1.295×, 1.136×.
The median hinted payload per question was 8,408.3, 853.2, 64.3, 6.6 MiB in input order. Hints measure requested payload and cannot establish physical reads.
