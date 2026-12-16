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

## Paired measurements

[Raw launches](raw/pieces171-time.json.gz) · [Transcript](raw/pieces171-time.log.gz)

A disables direct decoding. B uses the candidate default. Each model has 16 pairs. Time columns show medians. The paired ratio is the median of A divided by B, so values above one favor B. AB and BA split that ratio by which setting ran first. Overall divides summed times.

| Model | Interval | A ms | B ms | Paired ratio | B wins | AB | BA | Overall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | Vocabulary | 118.726 | 118.915 | 1.0406× | 9/16 | 0.9767× | 1.1116× | 1.0541× |
| qwen3-0.6b | Checker | 209.255 | 210.160 | 1.0313× | 9/16 | 0.9692× | 1.0656× | 1.0272× |
| qwen2.5-1.5b | Vocabulary | 125.287 | 106.168 | 1.0538× | 10/16 | 1.0538× | 1.0666× | 0.9722× |
| qwen2.5-1.5b | Checker | 214.802 | 195.951 | 0.9803× | 8/16 | 0.9807× | 0.9803× | 0.8811× |
| qwen3-4b | Vocabulary | 106.262 | 103.230 | 1.0297× | 9/16 | 1.0849× | 0.9663× | 1.0537× |
| qwen3-4b | Checker | 186.982 | 189.745 | 1.0108× | 9/16 | 1.0540× | 0.9744× | 1.0316× |
| granite-moe | Vocabulary | 30.712 | 29.921 | 0.9949× | 8/16 | 0.9949× | 1.0003× | 1.1385× |
| granite-moe | Checker | 52.387 | 56.194 | 0.9258× | 4/16 | 0.9019× | 0.9398× | 0.9480× |
| smollm2-135m | Vocabulary | 30.183 | 30.175 | 0.9891× | 6/16 | 0.9828× | 0.9922× | 1.0049× |
| smollm2-135m | Checker | 52.377 | 51.646 | 1.0200× | 9/16 | 1.0299× | 1.0120× | 1.1029× |

The checker also serializes the full vocabulary. Neither clock measures generation or time to first answer. These runs use recently read model files on one Linux machine.
