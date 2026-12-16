# Ending a Qwen3 response inside a draft

[Method](README.md) · [Build](build.json) · [Native checks](native.log) · [Decisions](captures.json)

The 4B target generated each response directly and with up to one, two or four proposals from the 0.6B draft. Within each CPU path, all four settings agreed on input IDs, returned IDs, text, stop reasons and full vocabulary score digests at every delivered position. The last request repeated the arithmetic warm-up, including its scores. This is a correctness check.

Counts below cover one setting. Each delivered token, including a natural end token, contributes 151,936 FP32 scores.

| CPU path | Log | Requests | Prompt IDs | Output IDs | Natural stops | FP32 values compared |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Automatic](raw/stop210-check.json.gz) | [Log](raw/stop210-check.log.gz) | 6 | 387 | 46 | 4 | 6,989,056 |
| [AVX2](raw/stop210-avx2.json.gz) | [Log](raw/stop210-avx2.log.gz) | 6 | 387 | 46 | 4 | 6,989,056 |

## Target verification

Accepted counts proposals kept before the target decision. A matching end token before the last proposal is itself that decision. If the final proposal ends the response, the extra target token can be omitted. Unused score rows include uncommitted positions after a rejection or stop. Only rows producing delivered tokens enter the comparison.

| CPU path | Setting | Target graphs | Proposed | Accepted | Early matches | Omitted bonuses | Score rows | Unused rows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Automatic | direct | 46 | 0 | 0 | 0 | 0 | 46 | 0 |
| Automatic | draft1 | 32 | 24 | 15 | 0 | 1 | 56 | 10 |
| Automatic | draft2 | 29 | 40 | 17 | 1 | 0 | 69 | 23 |
| Automatic | draft4 | 26 | 63 | 20 | 1 | 0 | 89 | 43 |
| AVX2 | direct | 46 | 0 | 0 | 0 | 0 | 46 | 0 |
| AVX2 | draft1 | 32 | 24 | 15 | 0 | 1 | 56 | 10 |
| AVX2 | draft2 | 29 | 40 | 17 | 1 | 0 | 69 | 23 |
| AVX2 | draft4 | 26 | 63 | 20 | 1 | 0 | 89 | 43 |

## Matched end tokens before the last proposal

Positions start at one within the current draft. The table lists each event in request order.

| CPU path | Setting | Request | End position | Proposals in batch |
| --- | --- | --- | ---: | ---: |
| Automatic | draft2 | sentence | 1 | 2 |
| Automatic | draft4 | sentence | 1 | 4 |
| AVX2 | draft2 | sentence | 1 | 2 |
| AVX2 | draft4 | sentence | 1 | 4 |
