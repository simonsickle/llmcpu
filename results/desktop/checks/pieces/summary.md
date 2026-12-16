# Loading the byte-pair vocabulary

[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)

[Five settings per model](raw/pieces171-check.json.gz) · [Transcript](raw/pieces171-check.log.gz)

All five settings matched the full stock vocabulary payload for each model. The three Qwen vocabularies exercise direct decoding. The smaller vocabularies serve as controls.

| Model | Tokens | Merges | Payload bytes | Direct decoding eligible |
| --- | ---: | ---: | ---: | --- |
| qwen3-0.6b | 151,936 | 151,387 | 6,906,045 | Yes |
| qwen2.5-1.5b | 151,936 | 151,387 | 6,905,997 | Yes |
| qwen3-4b | 151,936 | 151,387 | 6,906,045 | Yes |
| granite-moe | 49,155 | 48,891 | 2,015,968 | No |
| smollm2-135m | 49,152 | 48,900 | 2,101,046 | No |
