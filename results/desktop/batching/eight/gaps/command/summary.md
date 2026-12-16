# Eight slots with indexed attention

[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)

Each check compares the ordinary pool and the indexed pool with serial answers. Counts below describe the indexed pool, including probes in the full vocabulary score total. Separated graphs contain active slots with at least one gap.

| Model | CPU path | Console | Score rows | FP32 scores | Live refills | Separated graphs |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| qwen3-0.6b | [Automatic](raw/gap123-q3-check.json.gz) | [Log](raw/gap123-q3-check.log.gz) | 384 | 58,343,424 | 24 | 29 |
| qwen3-0.6b | [AVX2](raw/gap123-q3-avx2.json.gz) | [Log](raw/gap123-q3-avx2.log.gz) | 384 | 58,343,424 | 24 | 28 |
| granite-moe | [Automatic](raw/gap123-granite-check.json.gz) | [Log](raw/gap123-granite-check.log.gz) | 373 | 18,334,815 | 24 | 29 |
| granite-moe | [AVX2](raw/gap123-granite-avx2.json.gz) | [Log](raw/gap123-granite-avx2.log.gz) | 373 | 18,334,815 | 24 | 28 |

## qwen3-0.6b queue times

[Raw pairs](raw/gap123-q3-time.json.gz) · [Log](raw/gap123-q3-time.log.gz)

32 requests produced 336 output IDs. Median throughput changed from 4.92 to 5.38 requests/s and from 51.71 to 56.51 output IDs/s.

A uses the ordinary pool and B enables indexed attention. The arm columns show independent medians. Ratios above one favor B. AB and BA split paired medians by launch order.

| Metric | A | B | Paired A/B | B wins | AB | BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Queue seconds | 6.498 | 5.946 | 1.0698× | 4/6 | 1.0758× | 0.9993× |
| Median request ms | 1491.233 | 1498.797 | 1.0162× | 4/6 | 1.0522× | 0.9121× |
| p95 request ms | 3053.730 | 2963.873 | 0.9948× | 3/6 | 1.0800× | 0.9457× |
| p95 completion ms | 6398.626 | 5834.018 | 1.0734× | 4/6 | 1.0755× | 0.9979× |
| Graph calls | 118.500 | 85.000 | 1.4076× | 6/6 | 1.3523× | 1.4684× |

## granite-moe queue times

[Raw pairs](raw/gap123-granite-time.json.gz) · [Log](raw/gap123-granite-time.log.gz)

32 requests produced 309 output IDs. Median throughput changed from 7.70 to 7.58 requests/s and from 74.31 to 73.22 output IDs/s.

A uses the ordinary pool and B enables indexed attention. The arm columns show independent medians. Ratios above one favor B. AB and BA split paired medians by launch order.

| Metric | A | B | Paired A/B | B wins | AB | BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Queue seconds | 4.161 | 4.223 | 1.0306× | 5/6 | 1.0643× | 1.0242× |
| Median request ms | 954.947 | 958.477 | 0.9973× | 3/6 | 1.0164× | 0.9782× |
| p95 request ms | 1758.289 | 1831.272 | 1.0303× | 4/6 | 1.0754× | 1.0056× |
| p95 completion ms | 4068.549 | 4099.433 | 1.0287× | 5/6 | 1.0688× | 1.0224× |
| Graph calls | 116.000 | 82.000 | 1.4390× | 6/6 | 1.4512× | 1.4026× |
