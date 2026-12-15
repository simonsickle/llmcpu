# Vocabulary scheduling with 24 singleton steps

[Protocol](README.md) · [Earlier eight-step comparison](../activation-reuse/summary.md)

Three pinned workers shared one mapped model. The scheduler issued tickets for up to 128 rows in A and 512 rows in B. The dot products and activation packing stayed the same.

| Model | A tickets per step | B tickets per step | FP32 scores checked with b13171 |
| --- | ---: | ---: | ---: |
| [qwen3-0.6b](raw/q8replica63-qwen3-0.6b-check.json) | 1,188 | 297 | 3,646,464 |
| [gpt-oss-20b](raw/q8replica63-gpt-oss-20b-check.json) | 1,572 | 393 | 4,826,112 |

Each proof compared four instrumented trials to the original dispatch. All five trajectories agreed on 25 full-vocabulary rows, including the last prompt row. The b13171 replay compared the 24 singleton outputs. The earlier study supplies an independent check of the first nine rows.

These checks establish score agreement. Fewer tickets alone do not establish a speedup.
