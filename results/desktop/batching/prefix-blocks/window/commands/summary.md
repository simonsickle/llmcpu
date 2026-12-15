# Keeping answers in order while scheduling across eight prompts

The input alternates between three editions of a fictional staff directory in the order 1, 2, 3, 1, 2, 3, 1, 2. Editions 1 and 2 share their first section. Both modes use a single 2,048-token slot, mapped CPU weights, three workers on CPUs 0, 2 and 4, greedy decoding, natural stops and an eight-token output cap.

A processes requests in input order with `--reuse-prefix`. B adds `--prefix-window 8`. All eight JSONL output records must arrive in their original order. Every process in a comparison must return the same stdout bytes, including the answers, token counts and stop reasons.

## Whole-command time by input mode

| Model | Mode | A s | B s | Paired ratio | B wins | Median s saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| granite-moe | chat | 28.438 | 15.491 | 1.842× | 4/4 | +13.000 |
| granite-moe | raw | 25.641 | 14.459 | 1.789× | 4/4 | +11.279 |
| qwen3-0.6b | chat | 35.925 | 17.984 | 1.934× | 4/4 | +17.307 |
| qwen3-0.6b | raw | 35.079 | 18.769 | 1.869× | 4/4 | +16.309 |

Every launch starts a Python process and bundled server. The full time runs through process exit. It includes startup, loading the model, building the queue, tokenization, inference, output and shutdown. Model, executable and script checks run before the timer starts. Reading the files can warm the OS page cache.

The four pairs run AB, BA, BA and AB. Reported times, ratios and seconds saved are separate medians. Ratios divide A time by B time within each pair. Above one favors B. A win requires strictly less time for B. Each four-launch ratio divides total A time by total B time for two consecutive opposite-order pairs.

## Delivery latency

Each row time starts at process launch and ends when the parent reads the newline completing that answer. A row therefore measures delivery of a complete JSON object. Several lines observed in one pipe read share a timestamp. Positive milliseconds added indicate a delay with the window. A separate streaming measurement would be needed for first-token latency.

### granite-moe · chat

Whole-command pair ratios in launch order were 1.719×, 1.848×, 1.836×, 1.998×. The A-first median was 1.858× and the B-first median was 1.842×. Four-launch ratios were 1.783×, 1.917×.

| Answer | A s | B s | Paired ratio | B wins | Median ms added |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amina | 3.955 | 3.553 | 1.103× | 4/4 | -362.1 |
| Clara | 6.795 | 13.649 | 0.506× | 0/4 | +6629.4 |
| Vera | 10.989 | 13.649 | 0.819× | 0/4 | +2435.7 |
| Jacob | 14.787 | 13.649 | 1.102× | 3/4 | -1362.3 |
| Fatima | 17.889 | 14.514 | 1.233× | 4/4 | -3375.4 |
| Willem | 21.722 | 14.514 | 1.497× | 4/4 | -7207.6 |
| Ingrid | 25.240 | 14.514 | 1.739× | 4/4 | -10725.6 |
| Bruno | 28.373 | 15.440 | 1.846× | 4/4 | -13000.5 |

### granite-moe · raw

Whole-command pair ratios in launch order were 1.973×, 1.997×, 1.605×, 1.571×. The A-first median was 1.772× and the B-first median was 1.801×. Four-launch ratios were 1.985×, 1.588×.

| Answer | A s | B s | Paired ratio | B wins | Median ms added |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amina | 3.378 | 3.830 | 0.877× | 1/4 | +479.2 |
| Clara | 5.974 | 12.959 | 0.472× | 0/4 | +6725.0 |
| Vera | 9.350 | 12.959 | 0.732× | 0/4 | +3505.1 |
| Jacob | 12.601 | 12.959 | 0.987× | 2/4 | +253.9 |
| Fatima | 15.387 | 13.701 | 1.138× | 4/4 | -1780.5 |
| Willem | 19.010 | 13.701 | 1.408× | 4/4 | -5403.8 |
| Ingrid | 22.800 | 13.701 | 1.672× | 4/4 | -9171.8 |
| Bruno | 25.599 | 14.412 | 1.792× | 4/4 | -11289.3 |

### qwen3-0.6b · chat

Whole-command pair ratios in launch order were 1.870×, 1.859×, 1.997×, 2.257×. The A-first median was 2.064× and the B-first median was 1.928×. Four-launch ratios were 1.865×, 2.123×.

| Answer | A s | B s | Paired ratio | B wins | Median ms added |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amina | 4.870 | 5.044 | 0.939× | 1/4 | +314.3 |
| Clara | 8.377 | 16.645 | 0.498× | 0/4 | +8185.1 |
| Vera | 13.082 | 16.645 | 0.770× | 1/4 | +3703.9 |
| Jacob | 17.677 | 16.645 | 1.048× | 4/4 | -768.1 |
| Fatima | 21.779 | 17.246 | 1.232× | 4/4 | -3987.6 |
| Willem | 26.699 | 17.246 | 1.505× | 4/4 | -8908.1 |
| Ingrid | 31.633 | 17.246 | 1.789× | 4/4 | -13841.8 |
| Bruno | 35.814 | 17.902 | 1.940× | 4/4 | -17305.0 |

### qwen3-0.6b · raw

Whole-command pair ratios in launch order were 1.883×, 2.129×, 1.854×, 1.810×. The A-first median was 1.847× and the B-first median was 1.992×. Four-launch ratios were 2.003×, 1.832×.

| Answer | A s | B s | Paired ratio | B wins | Median ms added |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amina | 5.214 | 5.370 | 0.979× | 2/4 | +112.0 |
| Clara | 8.853 | 17.111 | 0.513× | 0/4 | +8390.6 |
| Vera | 13.449 | 17.111 | 0.780× | 0/4 | +3794.8 |
| Jacob | 17.937 | 17.111 | 1.040× | 3/4 | -693.3 |
| Fatima | 21.572 | 17.804 | 1.201× | 4/4 | -3608.5 |
| Willem | 26.495 | 17.804 | 1.475× | 4/4 | -8530.9 |
| Ingrid | 30.966 | 17.804 | 1.730× | 4/4 | -13012.3 |
| Bruno | 34.935 | 18.575 | 1.881× | 4/4 | -16360.5 |

## Counts per command

| Model | Mode | Run | Launches | Input tokens | Outputs | EOS | Stop word | Limit |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite-moe | chat | Timed | 8 | 9,670 | 55 | 2 | 0 | 6 |
| granite-moe | chat | Smoke | 2 | 9,670 | 55 | 2 | 0 | 6 |
| granite-moe | raw | Timed | 8 | 9,606 | 61 | 1 | 0 | 7 |
| qwen3-0.6b | chat | Timed | 8 | 8,804 | 38 | 8 | 0 | 0 |
| qwen3-0.6b | chat | Smoke | 2 | 8,804 | 38 | 8 | 0 | 0 |
| qwen3-0.6b | raw | Timed | 8 | 8,708 | 64 | 0 | 0 | 8 |

Input counts include any reused tokens. Smoke commands contribute no timings. The application reports full prompt lengths, output counts, stops and text. Internal evaluation order, cache hits, token identity and FP32 score agreement require independent evidence. Results cover only these inputs and conditions.

## SHA-256 checksums

* Server `4036aa5673063e219f3009078734743bbe1311316bf909912eb20150900e815b`
* CLI `640232b623dffd21e227b379975645f4283c82b4faeea154c78dd93168e30b56`
* Launcher `ffa6aaf842d2774392fdbf267393be9fa824583ea8a8e2f9375b466716fbd59a`
* Questions `d9a17f25722c10ba75fcd38ab696466b8212209510e77bfbe277709bf9f497c8`
* granite-moe chat timed `ed8aa38a116642e9327bf590a84a43783e7a8f2d9fb01a8d6c0e4285a8377afd`
* granite-moe chat smoke `5f526877fce38e8d1ba731c891649d3e652af811c0822d750475263638c8217f`
* granite-moe raw timed `d4e99f1bea19c7ca136857cbce3ae2e49c2163cfcb83ff5bb32d5e0ac3e128a8`
* qwen3-0.6b chat timed `2ea42a16562c4164403054ebec3aa2c1d71e61e96e0e67d5511b52d795009709`
* qwen3-0.6b chat smoke `4ac9b0828ca5734ea18e8e56443a5588f572d511f13b0c5cd9ad788ef116b367`
* qwen3-0.6b raw timed `35acbca88810eeb9c8e0c36beb6ca7de1491dbc9b9836537d48f34e151725a98`
