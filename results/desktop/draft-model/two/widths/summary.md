# Checking one or three Qwen3 proposals at a time

[Method and rule](README.md) · [Measurements](captures.json) · [Server](../../../avx512/q4-decode/four-inputs/serve/build.json) · [Earlier chats](../paired/chat/summary.md)

A generates directly with Qwen3 4B. B lets Qwen3 0.6B propose one token. C raises the limit to three proposals. D also enables the four-input AVX-512 kernel. B, C and D all request the two-input kernel for single proposals. All settings allow natural stops and request four-row decoding.

**D missed the decision rule.** Ratios above one favor D. Relative to one proposal, the median paired ratio was 1.0272× for generation and 1.0263× for completion. At the same three-proposal limit, the four-input kernel alone yielded 1.0444× for generation. Relative to direct decoding, D achieved 1.1053× for generation and 1.0654× for completion.

## Target verification

Each setting matched direct generation on prompt IDs, output IDs, text, stop reasons and committed score digests within each CPU path. C and D matched each proposal decision. A and B reproduced the corresponding earlier chats, including the vocabulary scores. The table includes the arithmetic warm-up and repeat. Four-input checks count target passes with three guesses, even on AVX2. Only D on AVX-512 requests the specialized kernel for these checks. Early stops count matching end tokens before the final proposal. Unused bonuses count those suppressed after a final end-token match. Unused rows also include discarded branches.

| CPU | Log | Arm | Tokens | Target calls | Accepted / offered | Four-input checks | Early stops | Unused bonuses | Unused rows | FP32 scores |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/width271-check.json.gz) | [Log](raw/width271-check.log.gz) | A | 227 | 227 | — | 0 | 0 | 0 | 0 | 34,489,472 |
| [AVX-512 VNNI](raw/width271-check.json.gz) | [Log](raw/width271-check.log.gz) | B | 227 | 136 | 91 / 130 | 0 | 0 | 0 | 39 | 34,489,472 |
| [AVX-512 VNNI](raw/width271-check.json.gz) | [Log](raw/width271-check.log.gz) | C | 227 | 94 | 133 / 264 | 88 | 0 | 0 | 131 | 34,489,472 |
| [AVX-512 VNNI](raw/width271-check.json.gz) | [Log](raw/width271-check.log.gz) | D | 227 | 94 | 133 / 264 | 88 | 0 | 0 | 131 | 34,489,472 |
| [AVX2](raw/width271-avx2.json.gz) | [Log](raw/width271-avx2.log.gz) | A | 227 | 227 | — | 0 | 0 | 0 | 0 | 34,489,472 |
| [AVX2](raw/width271-avx2.json.gz) | [Log](raw/width271-avx2.log.gz) | B | 227 | 136 | 91 / 130 | 0 | 0 | 0 | 39 | 34,489,472 |
| [AVX2](raw/width271-avx2.json.gz) | [Log](raw/width271-avx2.log.gz) | C | 227 | 94 | 133 / 264 | 88 | 0 | 0 | 131 | 34,489,472 |
| [AVX2](raw/width271-avx2.json.gz) | [Log](raw/width271-avx2.log.gz) | D | 227 | 94 | 133 / 264 | 88 | 0 | 0 | 131 | 34,489,472 |

Across CPU modes, answers matched, score digests matched and proposal decisions matched. Only within-mode equality was required.

## Eight AVX-512 VNNI rounds

[Original timings](raw/width271-time.json.gz) · [Log](raw/width271-time.log.gz)

Each setting delivered 223 tokens over the four measured chats per round. Generation covers 219 tokens after the first predictions. Complete time includes prompt processing through stream closure. These clocks exclude server startup, tokenization, warm-up and reset. Each column uses medians of within-round sums.

| Setting | First tokens, ms | First to last, ms | Complete, ms | Generation tokens/s |
| --- | ---: | ---: | ---: | ---: |
| A | 3,587.73 | 17,302.47 | 20,708.40 | 12.66 |
| B | 3,954.84 | 15,616.05 | 19,526.37 | 14.02 |
| C | 3,818.13 | 15,886.07 | 19,630.13 | 13.79 |
| D | 3,830.99 | 15,446.89 | 19,280.94 | 14.18 |

### Paired comparisons

Ratios divide the left time by the right time in each round before taking the median. Above one favors the right setting. Wins, order splits, the ratio of summed times and the lowest individual chat ratio all refer to generation.

| Pair | First token | Complete | Generation | Wins | Left first | Right first | Overall | Lowest chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A/B | 0.8999× | 1.0685× | 1.1021× | 7/8 | 1.1513× | 1.1021× | 1.1411× | 0.9943× |
| A/C | 0.9452× | 1.0761× | 1.1026× | 6/8 | 1.0603× | 1.1144× | 1.0927× | 0.9471× |
| A/D | 0.9266× | 1.0654× | 1.1053× | 7/8 | 1.0721× | 1.2408× | 1.1579× | 0.9671× |
| B/C | 1.0170× | 0.9553× | 0.9515× | 3/8 | 1.0195× | 0.9362× | 0.9576× | 0.7733× |
| B/D | 1.0167× | 1.0263× | 1.0272× | 5/8 | 1.0550× | 1.0014× | 1.0147× | 0.8583× |
| C/D | 1.0180× | 1.0460× | 1.0444× | 5/8 | 1.0243× | 1.0721× | 1.0597× | 1.0273× |

### Decision for three proposals with the four-input kernel

D must pass every condition against each alternative. All checks use unrounded ratios. The first six conditions refer to the time between first and last tokens.

| Condition | A/D | B/D | C/D |
| --- | --- | --- | --- |
| Median generation > 1.03× | Pass | Miss | Pass |
| At least six wins | Pass | Miss | Miss |
| Median > 1× when D runs later | Pass | Pass | Pass |
| Median > 1× when D runs earlier | Pass | Pass | Pass |
| Ratio of sums > 1.01× | Pass | Pass | Pass |
| Every chat ≥ 0.95× | Pass | Miss | Pass |
| Complete request ≥ 1× | Pass | Pass | Pass |

### Individual chats

Each time is the median of eight launches. Generation rates omit the first token. A matched end token counts as delivered. Ratios compare the same request within a round.

| Chat | Tokens | Setting | First token, ms | Generation, ms | Complete, ms | Generation tokens/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| advice | 84 | A | 534.96 | 6,787.36 | 7,472.40 | 12.23 |
| advice | 84 | B | 643.48 | 6,292.26 | 6,879.23 | 13.19 |
| advice | 84 | C | 576.97 | 7,508.39 | 8,066.16 | 11.05 |
| advice | 84 | D | 573.16 | 7,129.21 | 7,778.16 | 11.64 |
| python | 26 | A | 704.54 | 2,124.90 | 2,814.33 | 11.77 |
| python | 26 | B | 797.08 | 1,580.78 | 2,451.23 | 15.82 |
| python | 26 | C | 750.14 | 1,477.82 | 2,258.23 | 16.92 |
| python | 26 | D | 767.63 | 1,414.27 | 2,185.81 | 17.68 |
| records | 55 | A | 1,124.07 | 3,965.63 | 5,097.38 | 13.62 |
| records | 55 | B | 1,213.23 | 3,503.31 | 4,776.90 | 15.41 |
| records | 55 | C | 1,301.71 | 3,014.04 | 4,270.15 | 17.92 |
| records | 55 | D | 1,175.07 | 2,843.36 | 4,096.84 | 18.99 |
| translation | 58 | A | 1,047.00 | 4,176.89 | 5,250.14 | 13.65 |
| translation | 58 | B | 1,235.22 | 3,973.70 | 5,208.38 | 14.34 |
| translation | 58 | C | 1,164.19 | 3,976.30 | 5,102.44 | 14.33 |
| translation | 58 | D | 1,214.37 | 3,819.71 | 4,989.90 | 14.92 |

| Chat | Pair | First token | Generation | Generation wins | Complete |
| --- | --- | ---: | ---: | ---: | ---: |
| advice | A/B | 0.8530× | 0.9943× | 4/8 | 0.9801× |
| advice | A/C | 0.9091× | 0.9471× | 1/8 | 0.9512× |
| advice | A/D | 0.9055× | 0.9671× | 4/8 | 0.9619× |
| advice | B/C | 1.0652× | 0.7733× | 2/8 | 0.7926× |
| advice | B/D | 1.0953× | 0.8583× | 2/8 | 0.8580× |
| advice | C/D | 0.9825× | 1.0417× | 6/8 | 1.0389× |
| python | A/B | 0.9350× | 1.2241× | 6/8 | 1.1329× |
| python | A/C | 0.9429× | 1.3850× | 8/8 | 1.2077× |
| python | A/D | 0.8956× | 1.4642× | 7/8 | 1.2748× |
| python | B/C | 1.0258× | 1.0952× | 5/8 | 1.0703× |
| python | B/D | 1.0572× | 1.1493× | 6/8 | 1.1636× |
| python | C/D | 0.9745× | 1.0435× | 4/8 | 1.0413× |
| records | A/B | 0.8854× | 1.1803× | 7/8 | 1.0980× |
| records | A/C | 0.8711× | 1.2960× | 8/8 | 1.1846× |
| records | A/D | 0.9428× | 1.4230× | 8/8 | 1.2686× |
| records | B/C | 0.9888× | 1.1567× | 8/8 | 1.1071× |
| records | B/D | 1.0649× | 1.2646× | 7/8 | 1.1986× |
| records | C/D | 1.1126× | 1.0940× | 6/8 | 1.0730× |
| translation | A/B | 0.8654× | 1.1055× | 6/8 | 1.0565× |
| translation | A/C | 0.8483× | 1.0960× | 6/8 | 1.0483× |
| translation | A/D | 0.8828× | 1.1265× | 7/8 | 1.0545× |
| translation | B/C | 1.0554× | 0.9529× | 3/8 | 0.9757× |
| translation | B/D | 1.0147× | 0.9872× | 4/8 | 1.0022× |
| translation | C/D | 0.9704× | 1.0273× | 4/8 | 1.0139× |

### Cost per confirmed token

Each window checks one to three guesses. The width columns count passes by guesses offered. A matched end token can stop a pass early or leave the target’s bonus unused. Window cost adds the proposal and verification timers before dividing by tokens delivered in those passes. The initial prediction and any final direct step are outside this cost.

| Chat | Arm | Accepted / offered | 1 guess | 2 guesses | 3 guesses | Tokens/window | Draft ms/window | Verify ms/window | Window ms/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| advice | B | 30 / 53 | 53 | 0 | 0 | 1.566 | 15.409 | 103.231 | 75.753 |
| advice | C | 41 / 126 | 0 | 0 | 42 | 1.976 | 41.920 | 136.772 | 90.422 |
| advice | D | 41 / 126 | 0 | 0 | 42 | 1.976 | 41.745 | 128.007 | 85.853 |
| python | B | 11 / 14 | 14 | 0 | 0 | 1.786 | 13.741 | 99.330 | 63.319 |
| python | C | 17 / 24 | 0 | 0 | 8 | 3.125 | 42.289 | 140.201 | 59.084 |
| python | D | 17 / 24 | 0 | 0 | 8 | 3.125 | 41.380 | 132.879 | 56.512 |
| records | B | 26 / 28 | 28 | 0 | 0 | 1.929 | 15.308 | 109.817 | 64.825 |
| records | C | 39 / 45 | 0 | 0 | 15 | 3.600 | 43.869 | 155.350 | 55.790 |
| records | D | 39 / 45 | 0 | 0 | 15 | 3.600 | 43.628 | 145.910 | 52.634 |
| translation | B | 24 / 33 | 33 | 0 | 0 | 1.727 | 15.525 | 104.413 | 69.574 |
| translation | C | 36 / 63 | 0 | 0 | 21 | 2.714 | 43.681 | 144.614 | 69.726 |
| translation | D | 36 / 63 | 0 | 0 | 21 | 2.714 | 43.985 | 136.948 | 67.001 |
| total | B | 91 / 128 | 128 | 0 | 0 | 1.711 | 15.474 | 106.431 | 71.250 |
| total | C | 133 / 258 | 0 | 0 | 86 | 2.547 | 43.002 | 141.634 | 72.505 |
| total | D | 133 / 258 | 0 | 0 | 86 | 2.547 | 43.960 | 136.166 | 70.499 |

### How often did three guesses help?

The counts below cover full three-guess windows in one round. C and D delivered the same tokens on every pass. One delivery can follow a first-guess miss or an early stop. Four deliveries require three accepted guesses and a bonus. A larger yield alone does not guarantee a faster answer.

| Chat | 1 token | 2 tokens | 3 tokens | 4 tokens |
| --- | ---: | ---: | ---: | ---: |
| advice | 17 | 14 | 6 | 5 |
| python | 1 | 1 | 2 | 4 |
| records | 2 | 0 | 0 | 13 |
| translation | 7 | 2 | 2 | 10 |
| total | 27 | 17 | 10 | 32 |

## Responses and format checks

The two CPU paths returned the same responses.

| Chat | Output tokens | Stop | Observations |
| --- | ---: | --- | --- |
| Bread advice | 84 | eos | 73 words, 3 punctuation endings |
| Python | 26 | eos | Parses as Python — no. One longest_word function — no. |
| Station records | 55 | eos | Exact numeric JSON object with unique keys — yes. |
| Spanish translation | 58 | eos | Only 09:30, 10:45 and 214, once each — yes. |

These checks describe the direct answers and do not affect the timing decision. An eos stop includes the end token. A limit stop can leave an answer unfinished.

Words are whitespace-separated. Endings count runs of periods, exclamation points or question marks before whitespace or the end of the reply. Abbreviations can count too. The Python check parses the entire reply and looks for one top-level synchronous function named longest_word with one positional parameter. No generated code runs. The translation check compares the numeric groups in any order. These tests cannot establish factual accuracy, function behavior or translation quality.

The replies below omit trailing whitespace on each line. The capture preserves it.

**Bread advice**

~~~text
Bread recipes ask you to let the dough rest so that the gluten in the flour has time to relax and strengthen, making the dough easier to shape and resulting in a better texture. Resting also allows the starches in the flour to absorb moisture more evenly, which helps the bread rise better and become softer. Plus, it gives the yeast time to work gently, leading to a more flavorful and airy loaf.
~~~

**Python**

~~~text
```python
def longest_word(strings):
    if not strings:
        return ""
    return max(strings, key=len)
```
~~~

**Station records**

~~~text
{"LARK": 486, "ALTO": 1250, "BRIM": 328, "PINE": 961, "SAND": 13, "LAKE": 238}
~~~

**Spanish translation**

~~~text
El taller comienza a las 09:30 en la sala 214. Por favor, traiga su cuaderno. Tomaremos una breve pausa a las 10:45 y luego compararemos los bocetos en parejas.
~~~
