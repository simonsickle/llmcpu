# Complete prompt blocks on dense Qwen models

The study uses mapped Q4_K_M weights, one 2,048-token slot and three CPU workers. Only verified captures appear below. The [protocol](README.md) separates score comparisons, server requests and command launches.

## Fixed-output server requests

Blocks matched fresh prefill on every output ID, response digest and full FP32 row digest in each score check. Each row contains 151,936 scores. The changed columns compare the ordinary automatic cache with fresh prefill. Same history counts changed rows up to and including the first differing generated ID per request.

| Model | Check | Output IDs | FP32 values per arm | Blocks reused / later input | Automatic reused | Changed rows | Same history | Changed IDs | Changed texts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen2.5-1.5b | [directory](raw/dense53-directory_qwen2.5-1.5b.json.gz) | 64 | 9,723,904 | 7,168 / 7,619 | 7,574 | 56 | 56 | 0 | 0 |

No paired server timing is included. Score-run clocks are excluded.
