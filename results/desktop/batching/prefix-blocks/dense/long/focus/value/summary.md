# Asking for the exact CSV value

[Method and fixed instructions](README.md) · [Responses and expected fields](captures.json) · [Model and source hashes](../launch.sha256)

These are counts of answers after trimming outer whitespace. EOS counts natural stops independently. Gains and losses count previously wrong answers that became correct and previously correct answers that became wrong. The stock sheet has no comparison instruction.

| Model | Input | Instruction | Exact | EOS | Gains | Losses |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [qwen2.5-1.5b](raw/value147-q2-check.json.gz) · [Log](raw/value147-q2-check.log.gz) | Directory | Original | 12/15 | 15/15 | — | — |
| [qwen2.5-1.5b](raw/value147-q2-check.json.gz) · [Log](raw/value147-q2-check.log.gz) | Directory | Value only | 15/15 | 15/15 | 3 | 0 |
| [qwen2.5-1.5b](raw/value147-q2-check.json.gz) · [Log](raw/value147-q2-check.log.gz) | Stock sheet | Value only | 10/10 | 10/10 | — | — |
| [qwen3-4b](raw/value147-q3-check.json.gz) · [Log](raw/value147-q3-check.log.gz) | Directory | Original | 15/15 | 15/15 | — | — |
| [qwen3-4b](raw/value147-q3-check.json.gz) · [Log](raw/value147-q3-check.log.gz) | Directory | Value only | 15/15 | 15/15 | 0 | 0 |
| [qwen3-4b](raw/value147-q3-check.json.gz) · [Log](raw/value147-q3-check.log.gz) | Stock sheet | Value only | 10/10 | 10/10 | — | — |

The original directory runs must reproduce the previous [selected-row replies](../summary.md) byte for byte. A different instruction changes the prompt and can change the answer.
