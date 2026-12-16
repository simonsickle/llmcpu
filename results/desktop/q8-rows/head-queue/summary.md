# Vocabulary scheduling with 24 singleton steps

[Protocol](README.md) · [Earlier eight-step comparison](../activation-reuse/summary.md)

Three pinned workers shared one mapped model. The scheduler issued tickets for up to 128 rows in A and 512 rows in B. The dot products and activation packing stayed the same.

| Model | A tickets per step | B tickets per step | FP32 scores checked with b13171 |
| --- | ---: | ---: | ---: |
| [qwen3-0.6b](raw/q8replica63-qwen3-0.6b-check.json) | 1,188 | 297 | 3,646,464 |
| [gpt-oss-20b](raw/q8replica63-gpt-oss-20b-check.json) | 1,572 | 393 | 4,826,112 |

Each proof compared four instrumented trials to the original dispatch. All five trajectories agreed on 25 full-vocabulary rows, including the last prompt row. The b13171 replay compared the 24 singleton outputs. The earlier study supplies an independent check of the first nine rows.

## Paired time per single-token call

For each trajectory, divide its total wall time by 24. The table shows the median of these per-step means for each schedule and separate medians of within-pair ratios. A/B above one favors B. Each order column includes six pairs. Full console logs preserve the per-pair wall and process CPU ratios.

| Model | A ms/step | B ms/step | A/B | B wins | A first | B first | Combined A/B | Ranked 3–10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [qwen3-0.6b](raw/q8replica63-qwen3-0.6b-time.json) | 21.96 | 21.93 | 1.0583× | [7/12](raw/q8replica63-qwen3-0.6b-time.log) | 1.0748× | 1.0405× | 1.0425× | 0.7181–1.5049 |
| [gpt-oss-20b](raw/q8replica63-gpt-oss-20b-time.json) | 83.06 | 82.43 | 1.0001× | [6/12](raw/q8replica63-gpt-oss-20b-time.log) | 1.0170× | 0.9573× | 1.0044× | 0.9367–1.0940 |

The clocks exclude prefill, setup, sampling and score verification. The repeated trajectories share a process and one history per model. This limits conclusions about other prompts, longer contexts and other CPUs.
