# Shared documents with 4,096 positions on dense Qwen models

[Method](README.md) · [Statistics](captures.json) · [Build](link.json) · [Launch manifest](launch.sha256)

Three questions use one mapped slot and three CPU workers. The first prompt has no cache hit. The comparison checks every vocabulary score for the four generated tokens of each question.

| CPU | Log | Model | Input IDs | Reused IDs | Evaluated with reuse | Output IDs | FP32 per setting | Tuned operations |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Automatic](raw/long120-q3-check.json.gz) | [Log](raw/long120-q3-check.log.gz) | qwen3-4b | 6,449 | 4,096 | 2,353 | 12 | 1,823,232 | products, transpose, masks, paired, prefetch, four |
| [AVX2](raw/long120-q3-avx2.json.gz) | [Log](raw/long120-q3-avx2.log.gz) | qwen3-4b | 6,449 | 4,096 | 2,353 | 12 | 1,823,232 | — |
| [Automatic](raw/long120-q2-check.json.gz) | [Log](raw/long120-q2-check.log.gz) | qwen2.5-1.5b | 6,449 | 4,096 | 2,353 | 12 | 1,823,232 | — |
| [AVX2](raw/long120-q2-avx2.json.gz) | [Log](raw/long120-q2-avx2.log.gz) | qwen2.5-1.5b | 6,449 | 4,096 | 2,353 | 12 | 1,823,232 | — |

Each score check compares fresh requests, recomputation and complete-block reuse within the same CPU setting. Qwen3 also checks tuned attention with reuse.
On qwen3-4b, automatic and AVX2 trajectories matched.
On qwen2.5-1.5b, automatic and AVX2 trajectories matched.

## qwen3-4b queue times

[Raw timings](raw/long120-q3-time.json.gz) · [Log](raw/long120-q3-time.log.gz)

A recomputes each prompt with ordinary attention. B reuses full blocks with tuned attention. This comparison combines two changes and cannot separate their contributions.

A and B show median times on running servers. Ratios divide A’s time by B’s. AB and BA split the paired medians by launch order. Overall divides the sums of all four pairs.

| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete queue | 116,229.71 | 38,220.86 | 3.0521× | 4/4 | 3.1346× | 2.9825× | 3.0573× |
| First question to first token | 38,506.34 | 32,767.16 | 1.1970× | 4/4 | 1.1970× | 1.1757× | 1.1860× |
| Two follow-up waits to first token, summed | 76,600.42 | 4,303.51 | 17.7703× | 4/4 | 19.6295× | 16.8378× | 18.1371× |
| Server prompt processing, summed | 114,820.77 | 37,060.68 | 3.1131× | 4/4 | 3.1915× | 3.0352× | 3.1122× |

## qwen2.5-1.5b queue times

[Raw timings](raw/long120-q2-time.json.gz) · [Log](raw/long120-q2-time.log.gz)

A recomputes each prompt with ordinary attention. B reuses full blocks.

A and B show median times on running servers. Ratios divide A’s time by B’s. AB and BA split the paired medians by launch order. Overall divides the sums of all four pairs.

| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete queue | 40,668.49 | 15,900.99 | 2.5894× | 4/4 | 2.5894× | 2.4983× | 2.5168× |
| First question to first token | 13,410.69 | 13,456.53 | 0.9854× | 2/4 | 1.0070× | 0.9433× | 0.9644× |
| Two follow-up waits to first token, summed | 27,081.49 | 1,980.53 | 13.8792× | 4/4 | 13.8792× | 13.5583× | 13.4398× |
| Server prompt processing, summed | 40,130.00 | 15,429.92 | 2.6359× | 4/4 | 2.6359× | 2.5443× | 2.5615× |
