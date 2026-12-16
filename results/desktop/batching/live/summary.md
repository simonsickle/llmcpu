# Replies over an open input pipe

[Method](README.md) · [Timing details](captures.json) · [Launch manifest](launch.sha256)

Eleven questions arrive in bursts of 1, 3, 4, 2 and 1. The first ten answers had to arrive before the producer could finish writing the input. The last row has no newline. It completes at EOF.

Each run compares one serial slot with four and eight live slots. The commands emitted identical bytes in input order within each row below. The last column counts matches to the [earlier one-slot answers](../eight/gaps/natural/summary.md) on the selected questions.

| Model | CPU path | Prompt tokens | Generated tokens | Natural stops | Prior matches |
| --- | --- | ---: | ---: | ---: | ---: |
| [granite-moe](raw/live139-granite-check.json.gz) | [Automatic](raw/live139-granite-check.log.gz) | 242 | 89 | 5/11 | 11/11 |
| [granite-moe](raw/live139-granite-avx2.json.gz) | [AVX2](raw/live139-granite-avx2.log.gz) | 242 | 89 | 5/11 | 11/11 |
| [qwen3-0.6b](raw/live139-q3-check.json.gz) | [Automatic](raw/live139-q3-check.log.gz) | 267 | 105 | 4/11 | 11/11 |
| [qwen3-0.6b](raw/live139-q3-avx2.json.gz) | [AVX2](raw/live139-q3-avx2.log.gz) | 267 | 105 | 4/11 | 11/11 |
