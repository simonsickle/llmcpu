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

## granite-moe

[Launches](raw/live139-granite-time.json.gz) · [Log](raw/live139-granite-time.log.gz)

Times are medians from six fresh launches per setting. Paired ratios divide one-slot time by live time within each round. Values above one favor live mode. Order columns split the rounds by which command ran first.

| Live slots | Interval | Serial ms | Live ms | Paired ratio | Wins | Serial first | Live first |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | First reply | 566.35 | 583.50 | 1.042× | 3/6 | 1.621× | 0.895× |
| 4 | After first reply | 1,853.75 | 1,642.82 | 1.110× | 6/6 | 1.193× | 1.053× |
| 4 | All replies | 2,479.33 | 2,306.17 | 1.057× | 4/6 | 1.299× | 1.045× |
| 4 | Whole command | 2,595.24 | 2,388.68 | 1.052× | 4/6 | 1.285× | 1.040× |
| 8 | First reply | 566.35 | 692.51 | 0.816× | 2/6 | 1.329× | 0.730× |
| 8 | After first reply | 1,853.75 | 1,681.19 | 1.123× | 6/6 | 1.108× | 1.214× |
| 8 | All replies | 2,479.33 | 2,321.44 | 1.035× | 5/6 | 1.168× | 1.000× |
| 8 | Whole command | 2,595.24 | 2,451.71 | 1.043× | 4/6 | 1.162× | 1.021× |

## qwen3-0.6b

[Launches](raw/live139-q3-time.json.gz) · [Log](raw/live139-q3-time.log.gz)

Times are medians from six fresh launches per setting. Paired ratios divide one-slot time by live time within each round. Values above one favor live mode. Order columns split the rounds by which command ran first.

| Live slots | Interval | Serial ms | Live ms | Paired ratio | Wins | Serial first | Live first |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | First reply | 473.04 | 507.56 | 0.911× | 1/6 | 0.902× | 0.919× |
| 4 | After first reply | 3,614.75 | 3,047.43 | 1.189× | 6/6 | 1.176× | 1.217× |
| 4 | All replies | 4,168.56 | 3,608.57 | 1.140× | 6/6 | 1.140× | 1.140× |
| 4 | Whole command | 4,264.11 | 3,689.71 | 1.141× | 6/6 | 1.152× | 1.130× |
| 8 | First reply | 473.04 | 677.64 | 0.747× | 0/6 | 0.738× | 0.804× |
| 8 | After first reply | 3,614.75 | 2,800.46 | 1.295× | 6/6 | 1.301× | 1.290× |
| 8 | All replies | 4,168.56 | 3,570.72 | 1.191× | 6/6 | 1.191× | 1.190× |
| 8 | Whole command | 4,264.11 | 3,703.71 | 1.182× | 6/6 | 1.178× | 1.187× |
