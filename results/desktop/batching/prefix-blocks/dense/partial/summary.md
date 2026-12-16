# Reusing part of a prompt block on dense Qwen models

[Method](README.md) · [Statistics](captures.json) · [Build](link.json) · [Launch manifest](launch.sha256)

A reuses complete 256-token blocks. B can reuse additional groups of 32 tokens. Each queue has three questions, with no cache hit on the first question. Counts cover the entire queue. The FP32 total counts vocabulary scores for one setting.

| Check | Log | Model | Input IDs | Reused A | Reused B | Evaluated A | Evaluated B | Output IDs | FP32 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/partial116-q3-check.json.gz) | [Log](raw/partial116-q3-check.log.gz) | qwen3-4b | 2,225 | 1,024 | 1,344 | 1,201 | 881 | 12 | 1,823,232 |
| [AVX2](raw/partial116-q3-avx2.json.gz) | [Log](raw/partial116-q3-avx2.log.gz) | qwen3-4b | 2,225 | 1,024 | 1,344 | 1,201 | 881 | 12 | 1,823,232 |
| [Automatic](raw/partial116-q2-check.json.gz) | [Log](raw/partial116-q2-check.log.gz) | qwen2.5-1.5b | 2,225 | 1,024 | 1,344 | 1,201 | 881 | 12 | 1,823,232 |
| [AVX2](raw/partial116-q2-avx2.json.gz) | [Log](raw/partial116-q2-avx2.log.gz) | qwen2.5-1.5b | 2,225 | 1,024 | 1,344 | 1,201 | 881 | 12 | 1,823,232 |

Each check compares output IDs and score digests within one CPU setting.
On qwen3-4b, the automatic and AVX2 trajectories matched.
On qwen2.5-1.5b, the automatic and AVX2 trajectories matched.

## qwen3-4b at 2,048 positions

[Raw timings](raw/partial116-q3-time.json.gz) · [Log](raw/partial116-q3-time.log.gz)

Times are separate medians in milliseconds. Ratios divide A’s time by B’s. Above one favors B. AB and BA show paired medians for each order. Overall divides the sums of the four intervals.

| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete queue | 19,522.82 | 16,135.41 | 1.2227× | 4/4 | 1.2227× | 1.2134× | 1.2147× |
| First question to first token | 11,267.94 | 11,775.51 | 0.9368× | 1/4 | 0.9208× | 0.9664× | 0.9409× |
| Two follow-up waits to first token, summed | 7,520.59 | 3,322.26 | 2.3095× | 4/4 | 2.3812× | 2.2059× | 2.2849× |
| Server prompt processing, summed | 18,537.11 | 15,086.35 | 1.2381× | 4/4 | 1.2381× | 1.2353× | 1.2332× |

## qwen2.5-1.5b at 2,048 positions

[Raw timings](raw/partial116-q2-time.json.gz) · [Log](raw/partial116-q2-time.log.gz)

Times are separate medians in milliseconds. Ratios divide A’s time by B’s. Above one favors B. AB and BA show paired medians for each order. Overall divides the sums of the four intervals.

| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete queue | 7,855.67 | 5,456.88 | 1.4051× | 4/4 | 1.4394× | 1.3913× | 1.4151× |
| First question to first token | 4,352.45 | 3,935.56 | 1.0816× | 4/4 | 1.1180× | 1.0463× | 1.0820× |
| Two follow-up waits to first token, summed | 3,028.54 | 1,081.73 | 2.7601× | 4/4 | 2.7706× | 2.7477× | 2.7539× |
| Server prompt processing, summed | 7,390.10 | 5,013.05 | 1.4313× | 4/4 | 1.4740× | 1.4167× | 1.4450× |
