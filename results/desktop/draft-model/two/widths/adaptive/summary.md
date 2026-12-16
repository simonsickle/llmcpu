# Choosing the Qwen3 draft length during each answer

[Method](README.md) · [Statistics](captures.json) · [Server](build.json) · [Native checks](native.log) · [Previous fixed limits](../summary.md)

Qwen3 4B generates directly in A. The 0.6B model proposes up to one token in B, up to three in C and either one or three in D. D starts each answer with one guess and estimates the next length from the last 16 observed results. C and D both enable the four-input AVX-512 kernel. All four settings use the same model files for the target and allow natural stops.

**D missed the decision rule.** Ratios above one favor D. Across the four new chats, the following paired ratios compare each baseline with D. Completion includes prompt processing.

| Baseline | Generation | D wins | Complete | D wins |
| --- | ---: | ---: | ---: | ---: |
| A | 1.0740× | 7/8 | 1.0329× | 6/8 |
| B | 1.0076× | 4/8 | 1.0040× | 6/8 |
| C | 1.0439× | 6/8 | 1.0284× | 5/8 |

## Target verification

Within each CPU path, all settings matched direct generation on the prompts, delivered token IDs, text, stop reasons and every committed vocabulary digest. The replay also checked every adaptive decision against earlier verdicts in that request. Counts below include both arithmetic controls. The columns for one, two and three guesses count actual verification passes. Near the output limit C can check two guesses. Unused rows include rejected branches and unused bonuses.

| CPU | Log | Setting | Tokens | Target calls | Accepted / offered | 1 guess | 2 guesses | 3 guesses | Early stops | Unused bonuses | Unused rows | FP32 scores |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/adapt281-check.json.gz) | [Log](raw/adapt281-check.log.gz) | A | 198 | 198 | — | 0 | 0 | 0 | 0 | 0 | 0 | 30,083,328 |
| [AVX-512 VNNI](raw/adapt281-check.json.gz) | [Log](raw/adapt281-check.log.gz) | B | 198 | 116 | 82 / 110 | 110 | 0 | 0 | 0 | 0 | 28 | 30,083,328 |
| [AVX-512 VNNI](raw/adapt281-check.json.gz) | [Log](raw/adapt281-check.log.gz) | C | 198 | 79 | 119 / 219 | 0 | 0 | 73 | 0 | 0 | 100 | 30,083,328 |
| [AVX-512 VNNI](raw/adapt281-check.json.gz) | [Log](raw/adapt281-check.log.gz) | D | 198 | 95 | 103 / 157 | 55 | 0 | 34 | 0 | 0 | 54 | 30,083,328 |
| [AVX2](raw/adapt281-avx2.json.gz) | [Log](raw/adapt281-avx2.log.gz) | A | 198 | 198 | — | 0 | 0 | 0 | 0 | 0 | 0 | 30,083,328 |
| [AVX2](raw/adapt281-avx2.json.gz) | [Log](raw/adapt281-avx2.log.gz) | B | 198 | 116 | 82 / 110 | 110 | 0 | 0 | 0 | 0 | 28 | 30,083,328 |
| [AVX2](raw/adapt281-avx2.json.gz) | [Log](raw/adapt281-avx2.log.gz) | C | 198 | 79 | 119 / 219 | 0 | 0 | 73 | 0 | 0 | 100 | 30,083,328 |
| [AVX2](raw/adapt281-avx2.json.gz) | [Log](raw/adapt281-avx2.log.gz) | D | 198 | 95 | 103 / 157 | 55 | 0 | 34 | 0 | 0 | 54 | 30,083,328 |

Across CPU modes, answers matched, score digests matched and proposal decisions matched. Only within-mode equality was required.

## Eight AVX-512 VNNI rounds

[Original timings](raw/adapt281-time.json.gz) · [Log](raw/adapt281-time.log.gz)

Each setting delivered 194 tokens over the four measured chats per round. Generation covers 190 tokens after the first predictions. Complete time includes prompt processing through stream closure. These clocks exclude server startup, tokenization, warm-up and reset. Each column uses medians of within-round sums.

| Setting | First tokens, ms | First to last, ms | Complete, ms | Generation tokens/s |
| --- | ---: | ---: | ---: | ---: |
| A | 3,485.83 | 11,959.52 | 15,527.32 | 15.89 |
| B | 3,754.85 | 10,933.91 | 14,806.10 | 17.38 |
| C | 3,754.46 | 11,214.75 | 15,028.22 | 16.94 |
| D | 3,802.90 | 11,017.25 | 14,860.01 | 17.25 |

### Paired comparisons

Ratios divide the left time by the right time in each round before taking the median. Above one favors the right setting. Wins, order splits, the ratio of summed times and the lowest individual chat ratio all refer to generation.

| Pair | First token | Complete | Generation | Wins | Left first | Right first | Overall | Lowest chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A/B | 0.9028× | 1.0299× | 1.0739× | 6/8 | 1.0149× | 1.0884× | 1.0736× | 0.9265× |
| A/C | 0.9208× | 1.0332× | 1.0415× | 6/8 | 1.0243× | 1.1049× | 1.0444× | 0.8705× |
| A/D | 0.9220× | 1.0329× | 1.0740× | 7/8 | 1.0506× | 1.0740× | 1.0822× | 0.9108× |
| B/C | 1.0010× | 0.9792× | 0.9745× | 4/8 | 1.0153× | 0.9367× | 0.9728× | 0.8704× |
| B/D | 0.9859× | 1.0040× | 1.0076× | 4/8 | 1.0166× | 0.9943× | 1.0080× | 0.9310× |
| C/D | 0.9854× | 1.0284× | 1.0439× | 6/8 | 1.0250× | 1.0520× | 1.0362× | 0.9475× |

### Decision for adaptive proposals

D must pass every condition against each alternative. All checks use unrounded ratios. The first six conditions refer to the time between first and last tokens.

| Condition | A/D | B/D | C/D |
| --- | --- | --- | --- |
| Median generation > 1.03× | Pass | Miss | Pass |
| At least six wins | Pass | Miss | Pass |
| Median > 1× when D runs later | Pass | Pass | Pass |
| Median > 1× when D runs earlier | Pass | Miss | Pass |
| Ratio of sums > 1.01× | Pass | Miss | Pass |
| Every chat ≥ 0.95× | Miss | Miss | Miss |
| Complete request ≥ 1× | Pass | Pass | Pass |

### Individual chats

Each time is the median of eight launches. Generation rates omit the first token. A matched end token counts as delivered. Ratios compare the same request within a round.

| Chat | Tokens | Setting | First token, ms | Generation, ms | Complete, ms | Generation tokens/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| advice | 58 | A | 741.03 | 3,397.34 | 4,180.03 | 16.78 |
| advice | 58 | B | 696.12 | 3,480.55 | 4,199.53 | 16.38 |
| advice | 58 | C | 696.33 | 3,924.52 | 4,620.69 | 14.52 |
| advice | 58 | D | 715.42 | 3,700.75 | 4,406.37 | 15.40 |
| python | 19 | A | 654.53 | 1,165.03 | 1,820.06 | 15.45 |
| python | 19 | B | 807.39 | 1,001.30 | 1,815.52 | 17.98 |
| python | 19 | C | 763.70 | 921.84 | 1,685.68 | 19.53 |
| python | 19 | D | 732.84 | 963.10 | 1,691.31 | 18.69 |
| records | 65 | A | 1,062.40 | 4,093.08 | 5,178.54 | 15.64 |
| records | 65 | B | 1,161.52 | 3,430.39 | 4,583.97 | 18.66 |
| records | 65 | C | 1,173.53 | 3,084.18 | 4,279.66 | 20.75 |
| records | 65 | D | 1,162.72 | 3,178.71 | 4,361.93 | 20.13 |
| translation | 52 | A | 990.95 | 3,250.53 | 4,322.95 | 15.69 |
| translation | 52 | B | 1,102.76 | 2,949.43 | 4,052.90 | 17.29 |
| translation | 52 | C | 1,132.87 | 3,341.71 | 4,479.41 | 15.26 |
| translation | 52 | D | 1,156.56 | 3,097.41 | 4,271.07 | 16.47 |

| Chat | Pair | First token | Generation | Generation wins | Complete |
| --- | --- | ---: | ---: | ---: | ---: |
| advice | A/B | 1.0586× | 0.9265× | 2/8 | 0.9437× |
| advice | A/C | 1.0438× | 0.8705× | 1/8 | 0.8984× |
| advice | A/D | 1.0082× | 0.9108× | 2/8 | 0.9285× |
| advice | B/C | 1.0020× | 0.9020× | 2/8 | 0.9259× |
| advice | B/D | 0.9591× | 0.9310× | 2/8 | 0.9367× |
| advice | C/D | 0.9697× | 1.0615× | 7/8 | 1.0499× |
| python | A/B | 0.8108× | 1.1762× | 5/8 | 1.0081× |
| python | A/C | 0.8869× | 1.1820× | 7/8 | 1.0629× |
| python | A/D | 0.8850× | 1.1586× | 6/8 | 1.0452× |
| python | B/C | 1.0196× | 1.0479× | 6/8 | 1.0593× |
| python | B/D | 1.0858× | 1.0288× | 5/8 | 1.0862× |
| python | C/D | 1.0195× | 0.9475× | 3/8 | 0.9757× |
| records | A/B | 0.8640× | 1.1617× | 8/8 | 1.1015× |
| records | A/C | 0.9201× | 1.2895× | 8/8 | 1.1929× |
| records | A/D | 0.8625× | 1.2709× | 8/8 | 1.1670× |
| records | B/C | 0.9898× | 1.0731× | 7/8 | 1.0527× |
| records | B/D | 0.9970× | 1.1056× | 7/8 | 1.0757× |
| records | C/D | 0.9984× | 1.0189× | 5/8 | 1.0134× |
| translation | A/B | 0.8750× | 1.0950× | 5/8 | 1.0448× |
| translation | A/C | 0.8682× | 0.9883× | 4/8 | 0.9703× |
| translation | A/D | 0.8514× | 1.0529× | 6/8 | 1.0117× |
| translation | B/C | 0.9888× | 0.8704× | 1/8 | 0.8974× |
| translation | B/D | 0.9622× | 0.9673× | 3/8 | 0.9766× |
| translation | C/D | 0.9649× | 1.0618× | 6/8 | 1.0375× |

### Cost per confirmed token

Each window checks one to three guesses. The width columns count passes by guesses offered. A matched end token can stop a pass early or leave the target’s bonus unused. Window cost adds the proposal and verification timers before dividing by tokens delivered in those passes. The initial prediction and any final direct step are outside this cost.

| Chat | Arm | Accepted / offered | 1 guess | 2 guesses | 3 guesses | Tokens/window | Draft ms/window | Verify ms/window | Window ms/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| advice | B | 21 / 36 | 36 | 0 | 0 | 1.583 | 12.672 | 83.942 | 61.019 |
| advice | C | 31 / 78 | 0 | 0 | 26 | 2.192 | 36.623 | 114.446 | 68.814 |
| advice | D | 21 / 42 | 33 | 0 | 3 | 1.583 | 14.872 | 87.684 | 64.873 |
| python | B | 8 / 10 | 10 | 0 | 0 | 1.800 | 12.669 | 87.368 | 55.576 |
| python | C | 12 / 18 | 0 | 0 | 6 | 3.000 | 35.895 | 117.635 | 51.177 |
| python | D | 11 / 17 | 2 | 0 | 5 | 2.571 | 29.295 | 107.687 | 53.464 |
| records | B | 31 / 33 | 33 | 0 | 0 | 1.939 | 13.370 | 90.397 | 53.505 |
| records | C | 46 / 54 | 0 | 0 | 18 | 3.556 | 43.405 | 129.205 | 48.160 |
| records | D | 44 / 50 | 5 | 0 | 15 | 3.200 | 34.593 | 124.243 | 49.636 |
| translation | B | 22 / 29 | 29 | 0 | 0 | 1.759 | 13.302 | 88.311 | 57.783 |
| translation | C | 30 / 63 | 0 | 0 | 21 | 2.429 | 38.842 | 120.206 | 65.490 |
| translation | D | 27 / 46 | 13 | 0 | 11 | 2.125 | 25.657 | 103.597 | 60.694 |
| total | B | 82 / 108 | 108 | 0 | 0 | 1.759 | 13.086 | 88.097 | 57.514 |
| total | C | 119 / 213 | 0 | 0 | 71 | 2.676 | 39.213 | 118.969 | 58.990 |
| total | D | 103 / 155 | 53 | 0 | 34 | 2.184 | 23.501 | 102.740 | 57.945 |

### Tokens delivered by a three-guess pass

Each row counts only the passes that checked three guesses at once. One delivery can follow a first-guess miss or an early stop. Four deliveries require three matched guesses and a bonus. Fewer three-guess passes can mean that D spent less time on guesses the target would reject.

| Chat | Setting | 1 token | 2 tokens | 3 tokens | 4 tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| advice | C | 10 | 6 | 5 | 5 |
| advice | D | 1 | 2 | 0 | 0 |
| python | C | 1 | 1 | 1 | 3 |
| python | D | 1 | 1 | 1 | 2 |
| records | C | 2 | 1 | 0 | 15 |
| records | D | 1 | 1 | 0 | 13 |
| translation | C | 6 | 7 | 1 | 7 |
| translation | D | 3 | 3 | 0 | 5 |
| total | C | 19 | 15 | 7 | 30 |
| total | D | 6 | 7 | 1 | 20 |

## Responses and format checks

The observations describe direct answers and play no part in the speed decision. Words are whitespace-separated. Endings count runs of periods, question marks and exclamation marks before whitespace or the end of the response. We parse the entire Python reply without running it, compare the JSON object with all eight readings and reject duplicate keys. For the translation we compare the three numeric groups in any order. These checks cannot establish factual accuracy, function behavior or translation quality. A limit stop can truncate a reply.

Both CPU paths returned the same responses.

| Chat | Output IDs | Stop | Observation |
| --- | ---: | --- | --- |
| advice | 58 | eos | 51 words, 3 punctuation endings |
| python | 19 | eos | Parsed clamp with requested arguments and calls to min and max |
| records | 65 | eos | Exact JSON readings |
| translation | 52 | eos | Both times and platform retained |

**Advice**

<pre>A metal spoon feels colder because it conducts heat away from your hand faster than wood. Metal is a better conductor of heat, so it draws warmth from your skin more quickly. Wood is a poor conductor, so it doesn’t take heat away as fast and feels warmer to the touch.</pre>

**Python**

<pre>def clamp(value, low, high):
    return max(low, min(value, high))</pre>

**Records**

<pre>{&quot;WEST&quot;: 71, &quot;EAST&quot;: 68, &quot;NORTH&quot;: 72, &quot;SOUTH&quot;: 70, &quot;LOBBY&quot;: 64, &quot;ROOF&quot;: 43, &quot;TOWER&quot;: 51, &quot;BRIDGE&quot;: 60}</pre>

**Translation**

<pre>El tren a Valencia parte de la plataforma 6 a las 08:45. Por favor, llegue antes de las 08:30 y traiga su boleto. Puede comprar un café en la estación.</pre>
