# Switching between directories with dense Qwen models

[Method](README.md) · [Build](build.json) · [Native checks](native.log) · [Answers and clocks](captures.json)

A keeps one prompt history. B keeps four. Both serve the same questions in input order. The eight-question queue revisits three directories. The seven-question queue tests eviction. An exact answer must end naturally and match the requested field, including case and whitespace.

For each check, A and B matched on prompt and output IDs, text, stops and full vocabulary score digests. The revisits also matched the [earlier input-order command](../../dense/window/README.md). Counts describe one setting. A high-water mark includes weights and other server allocations.

| Model | Check | Log | Queue | Exact | Prompt IDs | Output IDs | FP32 scores |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | [AVX-512](raw/desk208-q2-check.json.gz) | [Log](raw/desk208-q2-check.log.gz) | Revisits | 5/8 | 8,932 | 35 | 5,317,760 |
| Qwen2.5 1.5B | [AVX-512](raw/desk208-q2-check.json.gz) | [Log](raw/desk208-q2-check.log.gz) | Eviction | 0/7 | 2,944 | 74 | 11,243,264 |
| Qwen3 4B | [AVX-512](raw/desk208-q3-check.json.gz) | [Log](raw/desk208-q3-check.log.gz) | Revisits | 8/8 | 8,764 | 26 | 3,950,336 |
| Qwen3 4B | [AVX-512](raw/desk208-q3-check.json.gz) | [Log](raw/desk208-q3-check.log.gz) | Eviction | 7/7 | 2,797 | 16 | 2,430,976 |
| Qwen2.5 1.5B | [AVX2](raw/desk208-q2-avx2.json.gz) | [Log](raw/desk208-q2-avx2.log.gz) | Revisits | 5/8 | 8,932 | 35 | 5,317,760 |
| Qwen2.5 1.5B | [AVX2](raw/desk208-q2-avx2.json.gz) | [Log](raw/desk208-q2-avx2.log.gz) | Eviction | 0/7 | 2,944 | 74 | 11,243,264 |
| Qwen3 4B | [AVX2](raw/desk208-q3-avx2.json.gz) | [Log](raw/desk208-q3-avx2.log.gz) | Revisits | 8/8 | 8,764 | 26 | 3,950,336 |
| Qwen3 4B | [AVX2](raw/desk208-q3-avx2.json.gz) | [Log](raw/desk208-q3-avx2.log.gz) | Eviction | 7/7 | 2,797 | 16 | 2,430,976 |

## Prompt tokens and peak server memory

| Model | CPU | Queue | A reused | B reused | A evaluated | B evaluated | A MiB | B MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | AVX-512 | Revisits | 768 | 5,120 | 8,164 | 3,812 | 1,100.7 | 1,141.6 |
| Qwen2.5 1.5B | AVX-512 | Eviction | 0 | 256 | 2,944 | 2,688 | 1,098.9 | 1,094.1 |
| Qwen3 4B | AVX-512 | Revisits | 768 | 5,120 | 7,996 | 3,644 | 2,770.6 | 2,953.3 |
| Qwen3 4B | AVX-512 | Eviction | 0 | 256 | 2,797 | 2,541 | 2,770.1 | 2,713.9 |
| Qwen2.5 1.5B | AVX2 | Revisits | 768 | 5,120 | 8,164 | 3,812 | 1,100.8 | 1,141.8 |
| Qwen2.5 1.5B | AVX2 | Eviction | 0 | 256 | 2,944 | 2,688 | 1,099.3 | 1,094.0 |
| Qwen3 4B | AVX2 | Revisits | 768 | 5,120 | 7,996 | 3,644 | 2,770.8 | 2,953.4 |
| Qwen3 4B | AVX2 | Eviction | 0 | 256 | 2,797 | 2,541 | 2,769.7 | 2,713.7 |

## Answers that missed the exact field

Both settings returned each response shown. Quotes and escapes preserve whitespace.

| Model | CPU | Queue | Name | Expected | Returned | Stop |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5 1.5B | AVX-512, AVX2 | Revisits | Fatima | `"R145"` | `"R257"` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Revisits | Willem | `"Willow"` | `"R264"` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Revisits | Ingrid | `"Dallas"` | `"Ingrid West's city is Dallas."` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Eviction | Amina | `"Paris"` | `"The city for A branch Amina is Paris."` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Eviction | Clara | `"Vancouver"` | `"The city for B branch Clara is Vancouver."` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Eviction | Vera | `"Auckland"` | `"The city for C branch Vera is Auckland."` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Eviction | Jacob | `"Denver"` | `"The city for D branch Jacob is Denver."` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Eviction | Fatima | `"London"` | `"The city for A branch Fatima is London."` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Eviction | Willem | `"Bern"` | `"The city for E branch Willem is Miami."` | eos |
| Qwen2.5 1.5B | AVX-512, AVX2 | Eviction | Ingrid | `"Dallas"` | `"The city for B branch Ingrid is Osaka."` | eos |

## Qwen2.5 1.5B with eight questions

[Command clocks](raw/desk208-q2-time.json.gz) · [Log](raw/desk208-q2-time.log.gz)

Times start at client launch except for the first-to-last interval. They mark complete replies. Times are medians in milliseconds. The paired ratio is the median of four A/B duration ratios. Above one favors B. Order columns show the median for each launch order. Overall divides summed times.

| Interval | A ms | B ms | Paired ratio | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First reply | 7,723.17 | 7,035.00 | 1.0400× | 3/4 | 1.1637× | 0.9933× | 1.0751× |
| Second reply | 13,478.12 | 13,284.56 | 0.9760× | 1/4 | 1.0144× | 0.9302× | 0.9724× |
| Last reply | 51,175.49 | 25,423.72 | 1.9979× | 4/4 | 2.0673× | 1.9673× | 2.0157× |
| Through exit | 51,289.77 | 25,539.08 | 1.9916× | 4/4 | 2.0624× | 1.9610× | 2.0100× |
| First to last reply | 43,141.67 | 18,471.34 | 2.3473× | 4/4 | 2.4275× | 2.3473× | 2.3818× |

## Qwen3 4B with eight questions

[Command clocks](raw/desk208-q3-time.json.gz) · [Log](raw/desk208-q3-time.log.gz)

Times start at client launch except for the first-to-last interval. They mark complete replies. Times are medians in milliseconds. The paired ratio is the median of four A/B duration ratios. Above one favors B. Order columns show the median for each launch order. Overall divides summed times.

| Interval | A ms | B ms | Paired ratio | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First reply | 19,808.12 | 20,385.55 | 0.9419× | 1/4 | 0.9832× | 0.9419× | 0.9574× |
| Second reply | 33,836.60 | 38,425.56 | 0.8685× | 1/4 | 0.8910× | 0.8685× | 0.8733× |
| Last reply | 135,664.33 | 67,476.42 | 1.9847× | 4/4 | 2.0095× | 1.9847× | 1.9907× |
| Through exit | 135,854.61 | 67,643.09 | 1.9822× | 4/4 | 2.0068× | 1.9822× | 1.9881× |
| First to last reply | 117,128.69 | 46,522.11 | 2.4555× | 4/4 | 2.4130× | 2.4555× | 2.4259× |
