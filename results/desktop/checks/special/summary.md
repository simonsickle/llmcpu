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
