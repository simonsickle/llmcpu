# Indexing special tokens during vocabulary loading

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

[Five settings per model](raw/index194-check.json.gz) · [Transcript](raw/index194-check.log.gz)

All five settings matched the full [historical vocabulary payload](../pieces/captures.json) for each model. The three Qwen vocabularies exercise the index. The smaller vocabularies serve as controls.

| Model | Tokens | Merges | Payload bytes | Index eligible |
| --- | ---: | ---: | ---: | --- |
| qwen3-0.6b | 151,936 | 151,387 | 6,906,045 | Yes |
| qwen2.5-1.5b | 151,936 | 151,387 | 6,905,997 | Yes |
| qwen3-4b | 151,936 | 151,387 | 6,906,045 | Yes |
| granite-moe | 49,155 | 48,891 | 2,015,968 | No |
| smollm2-135m | 49,152 | 48,900 | 2,101,046 | No |

## Paired measurements

[Raw launches](raw/index194-time.json.gz) · [Transcript](raw/index194-time.log.gz)

A disables the index. B uses the candidate default. Each model has 16 pairs. Time columns show medians. The paired ratio is the median of A divided by B, so values above one favor B. AB and BA split that ratio by which setting ran first. Overall divides summed times.

| Model | Interval | A ms | B ms | Paired ratio | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | Vocabulary | 91.341 | 81.121 | 1.1326× | 12/16 | 1.1747× | 1.1174× | 1.0960× |
| qwen3-0.6b | Checker | 159.936 | 145.527 | 1.1136× | 13/16 | 1.1136× | 1.1157× | 1.0754× |
| qwen2.5-1.5b | Vocabulary | 101.865 | 84.638 | 1.1643× | 12/16 | 1.2108× | 1.1014× | 1.1939× |
| qwen2.5-1.5b | Checker | 170.428 | 147.018 | 1.1090× | 13/16 | 1.1282× | 1.0272× | 1.1346× |
| qwen3-4b | Vocabulary | 97.883 | 83.831 | 1.1507× | 10/16 | 1.1374× | 1.1778× | 1.1075× |
| qwen3-4b | Checker | 165.748 | 163.723 | 0.9998× | 8/16 | 0.9985× | 1.1121× | 1.0419× |
| granite-moe | Vocabulary | 28.733 | 28.905 | 0.9899× | 7/16 | 0.9315× | 1.0117× | 0.9726× |
| granite-moe | Checker | 50.138 | 49.023 | 0.9973× | 8/16 | 0.9188× | 1.0256× | 0.9834× |
| smollm2-135m | Vocabulary | 27.564 | 27.698 | 0.9923× | 6/16 | 1.0243× | 0.9842× | 0.8753× |
| smollm2-135m | Checker | 46.859 | 47.398 | 1.0026× | 8/16 | 1.0305× | 0.9752× | 0.9147× |

The checker also serializes the full vocabulary. Neither clock measures generation or time to first answer. These runs use recently read model files on one Linux machine.
