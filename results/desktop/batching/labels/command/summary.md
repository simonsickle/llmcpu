# Classifying 16 messages with literal labels

[Method](README.md) · [Questions and intended labels](cases.py) · [Answers and timing pairs](captures.json)

Full decoding and bounded decoding selected the same label on all 16 requests within each check. Correct counts agreement with the intended label. The reset repeats the first message and is excluded. Token columns count only generated tokens. Full decoding reached EOS for all 16 answers. The FP32 total counts vocabulary scores checked at decisions shared by both modes.

| Model | CPU path | Log | Group | Correct | Full tokens | Bounded tokens | Bounded EOS | Matched FP32 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| granite-moe | [AVX-512](raw/label199-granite-check.json.gz) | [Log](raw/label199-granite-check.log.gz) | Routes | 8/12 | 47 | 12 | 0/12 | 589,860 |
| granite-moe | [AVX-512](raw/label199-granite-check.json.gz) | [Log](raw/label199-granite-check.log.gz) | Shared prefixes | 2/4 | 11 | 11 | 4/4 | 540,705 |
| granite-moe | [AVX-512](raw/label199-granite-check.json.gz) | [Log](raw/label199-granite-check.log.gz) | All | 10/16 | 58 | 23 | 4/16 | 1,130,565 |
| qwen3-0.6b | [AVX-512](raw/label199-q3-check.json.gz) | [Log](raw/label199-q3-check.log.gz) | Routes | 10/12 | 42 | 12 | 0/12 | 1,823,232 |
| qwen3-0.6b | [AVX-512](raw/label199-q3-check.json.gz) | [Log](raw/label199-q3-check.log.gz) | Shared prefixes | 4/4 | 12 | 12 | 4/4 | 1,823,232 |
| qwen3-0.6b | [AVX-512](raw/label199-q3-check.json.gz) | [Log](raw/label199-q3-check.log.gz) | All | 14/16 | 54 | 24 | 4/16 | 3,646,464 |
| qwen2.5-1.5b | [AVX-512](raw/label199-q2-check.json.gz) | [Log](raw/label199-q2-check.log.gz) | Routes | 10/12 | 42 | 12 | 0/12 | 1,823,232 |
| qwen2.5-1.5b | [AVX-512](raw/label199-q2-check.json.gz) | [Log](raw/label199-q2-check.log.gz) | Shared prefixes | 4/4 | 12 | 12 | 4/4 | 1,823,232 |
| qwen2.5-1.5b | [AVX-512](raw/label199-q2-check.json.gz) | [Log](raw/label199-q2-check.log.gz) | All | 14/16 | 54 | 24 | 4/16 | 3,646,464 |
| granite-moe | [AVX2](raw/label199-granite-avx2.json.gz) | [Log](raw/label199-granite-avx2.log.gz) | Routes | 8/12 | 47 | 12 | 0/12 | 589,860 |
| granite-moe | [AVX2](raw/label199-granite-avx2.json.gz) | [Log](raw/label199-granite-avx2.log.gz) | Shared prefixes | 2/4 | 11 | 11 | 4/4 | 540,705 |
| granite-moe | [AVX2](raw/label199-granite-avx2.json.gz) | [Log](raw/label199-granite-avx2.log.gz) | All | 10/16 | 58 | 23 | 4/16 | 1,130,565 |
| qwen3-0.6b | [AVX2](raw/label199-q3-avx2.json.gz) | [Log](raw/label199-q3-avx2.log.gz) | Routes | 10/12 | 42 | 12 | 0/12 | 1,823,232 |
| qwen3-0.6b | [AVX2](raw/label199-q3-avx2.json.gz) | [Log](raw/label199-q3-avx2.log.gz) | Shared prefixes | 4/4 | 12 | 12 | 4/4 | 1,823,232 |
| qwen3-0.6b | [AVX2](raw/label199-q3-avx2.json.gz) | [Log](raw/label199-q3-avx2.log.gz) | All | 14/16 | 54 | 24 | 4/16 | 3,646,464 |
| qwen2.5-1.5b | [AVX2](raw/label199-q2-avx2.json.gz) | [Log](raw/label199-q2-avx2.log.gz) | Routes | 10/12 | 42 | 12 | 0/12 | 1,823,232 |
| qwen2.5-1.5b | [AVX2](raw/label199-q2-avx2.json.gz) | [Log](raw/label199-q2-avx2.log.gz) | Shared prefixes | 4/4 | 12 | 12 | 4/4 | 1,823,232 |
| qwen2.5-1.5b | [AVX2](raw/label199-q2-avx2.json.gz) | [Log](raw/label199-q2-avx2.log.gz) | All | 14/16 | 54 | 24 | 4/16 | 3,646,464 |

## Messages that missed the intended label

Both modes made the same choice on each of these messages.

| Model | CPU path | Message | Intended | Selected |
| --- | --- | --- | --- | --- |
| granite-moe | AVX-512 | route-01 | Billing and refunds | Delivery and tracking |
| granite-moe | AVX-512 | route-02 | Product information | Returns and exchanges |
| granite-moe | AVX-512 | route-08 | Product information | Returns and exchanges |
| granite-moe | AVX-512 | route-11 | Returns and exchanges | Product information |
| granite-moe | AVX-512 | shared-02 | Invoice dispute | Invoice |
| granite-moe | AVX-512 | shared-04 | Card charged twice | Delivery delay |
| qwen3-0.6b | AVX-512 | route-07 | Account management | Technical support |
| qwen3-0.6b | AVX-512 | route-11 | Returns and exchanges | Product information |
| qwen2.5-1.5b | AVX-512 | route-02 | Product information | Technical support |
| qwen2.5-1.5b | AVX-512 | route-08 | Product information | Technical support |
| granite-moe | AVX2 | route-01 | Billing and refunds | Delivery and tracking |
| granite-moe | AVX2 | route-02 | Product information | Returns and exchanges |
| granite-moe | AVX2 | route-08 | Product information | Returns and exchanges |
| granite-moe | AVX2 | route-11 | Returns and exchanges | Product information |
| granite-moe | AVX2 | shared-02 | Invoice dispute | Invoice |
| granite-moe | AVX2 | shared-04 | Card charged twice | Delivery delay |
| qwen3-0.6b | AVX2 | route-07 | Account management | Technical support |
| qwen3-0.6b | AVX2 | route-11 | Returns and exchanges | Product information |
| qwen2.5-1.5b | AVX2 | route-02 | Product information | Technical support |
| qwen2.5-1.5b | AVX2 | route-08 | Product information | Technical support |

The 16 hand-written examples cover six routes and four prefix cases. They are too few to estimate general classification accuracy.
