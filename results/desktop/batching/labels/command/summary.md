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

## Fresh command timings

Times are medians in milliseconds from launching Python. Replies are complete output lines. Process exit includes shutdown. Each paired ratio divides full time by bounded time within a round and takes the median across four rounds. Above one favors bounded decoding. Order columns split the pairs by which mode ran first. Overall divides the summed times.

| Model | Log | Interval | Full ms | Bounded ms | Paired | Bounded wins | Full first | Bounded first | Overall |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [granite-moe](raw/label199-granite-time.json.gz) | [Log](raw/label199-granite-time.log.gz) | First reply | 475.10 | 471.23 | 1.098× | 3/4 | 1.098× | 0.997× | 1.041× |
| [granite-moe](raw/label199-granite-time.json.gz) | [Log](raw/label199-granite-time.log.gz) | Twelve routes | 3,167.58 | 2,749.17 | 1.092× | 3/4 | 1.013× | 1.172× | 1.081× |
| [granite-moe](raw/label199-granite-time.json.gz) | [Log](raw/label199-granite-time.log.gz) | All replies | 4,009.05 | 3,461.88 | 1.075× | 3/4 | 1.016× | 1.142× | 1.068× |
| [granite-moe](raw/label199-granite-time.json.gz) | [Log](raw/label199-granite-time.log.gz) | Process exit | 4,061.07 | 3,507.69 | 1.074× | 3/4 | 1.018× | 1.136× | 1.067× |
| [qwen3-0.6b](raw/label199-q3-time.json.gz) | [Log](raw/label199-q3-time.log.gz) | First reply | 759.57 | 645.36 | 1.158× | 3/4 | 1.488× | 1.036× | 1.249× |
| [qwen3-0.6b](raw/label199-q3-time.json.gz) | [Log](raw/label199-q3-time.log.gz) | Twelve routes | 4,195.23 | 3,556.30 | 1.227× | 3/4 | 1.280× | 1.104× | 1.183× |
| [qwen3-0.6b](raw/label199-q3-time.json.gz) | [Log](raw/label199-q3-time.log.gz) | All replies | 5,303.11 | 4,544.08 | 1.207× | 3/4 | 1.246× | 1.097× | 1.164× |
| [qwen3-0.6b](raw/label199-q3-time.json.gz) | [Log](raw/label199-q3-time.log.gz) | Process exit | 5,384.22 | 4,625.64 | 1.203× | 3/4 | 1.241× | 1.094× | 1.160× |
| [qwen2.5-1.5b](raw/label199-q2-time.json.gz) | [Log](raw/label199-q2-time.log.gz) | First reply | 894.50 | 825.23 | 1.135× | 3/4 | 1.135× | 1.104× | 1.116× |
| [qwen2.5-1.5b](raw/label199-q2-time.json.gz) | [Log](raw/label199-q2-time.log.gz) | Twelve routes | 6,926.24 | 5,975.21 | 1.196× | 4/4 | 1.091× | 1.223× | 1.150× |
| [qwen2.5-1.5b](raw/label199-q2-time.json.gz) | [Log](raw/label199-q2-time.log.gz) | All replies | 8,870.28 | 7,794.45 | 1.167× | 3/4 | 1.068× | 1.191× | 1.122× |
| [qwen2.5-1.5b](raw/label199-q2-time.json.gz) | [Log](raw/label199-q2-time.log.gz) | Process exit | 8,948.02 | 7,898.09 | 1.162× | 3/4 | 1.067× | 1.185× | 1.120× |
