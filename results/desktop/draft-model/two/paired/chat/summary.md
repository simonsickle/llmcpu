# Combining draft inputs on four new Qwen3 chats

[Method and rule](README.md) · [Measurements](captures.json) · [Server](../build.json) · [Previous trial](../summary.md)

A generates directly with Qwen3 4B. B adds a Qwen3 0.6B draft with immediate cache updates. C combines eligible updates with the next prediction. All three allow natural stops.

**C missed the follow-up rule.** Relative to B, the median paired speedup was 1.0280× for generation and 1.0244× for completion. C won 9 of 12 generation pairs. Relative to direct generation, the complete-request ratio was 1.0743×.

## Target verification

Within each CPU path every setting matched the direct prompt IDs, output IDs, text, stop reasons and committed score digests. B and C also matched each proposal decision. This table includes the arithmetic warm-up and repeat. Unused rows cover rejected guesses and undelivered bonuses. The FP32 column counts scores checked per setting.

| CPU | Log | Arm | Tokens | Target calls | Accepted / offered | Paired updates | Unused rows | FP32 scores |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/follow260-check.json.gz) | [Log](raw/follow260-check.log.gz) | A | 227 | 227 | — | 0 | 0 | 34,489,472 |
| [AVX-512 VNNI](raw/follow260-check.json.gz) | [Log](raw/follow260-check.log.gz) | B | 227 | 136 | 91 / 130 | 0 | 39 | 34,489,472 |
| [AVX-512 VNNI](raw/follow260-check.json.gz) | [Log](raw/follow260-check.log.gz) | C | 227 | 136 | 91 / 130 | 90 | 39 | 34,489,472 |
| [AVX2](raw/follow260-avx2.json.gz) | [Log](raw/follow260-avx2.log.gz) | A | 227 | 227 | — | 0 | 0 | 34,489,472 |
| [AVX2](raw/follow260-avx2.json.gz) | [Log](raw/follow260-avx2.log.gz) | B | 227 | 136 | 91 / 130 | 0 | 39 | 34,489,472 |
| [AVX2](raw/follow260-avx2.json.gz) | [Log](raw/follow260-avx2.log.gz) | C | 227 | 136 | 91 / 130 | 90 | 39 | 34,489,472 |

Across CPU modes, answers matched, score digests matched and proposal decisions matched. Only within-mode equality was required.

## Twelve AVX-512 VNNI rounds

[Original timings](raw/follow260-time.json.gz) · [Log](raw/follow260-time.log.gz)

Each setting delivered 223 tokens over the four measured chats per round. Generation covers 219 tokens after the first predictions. Complete time includes prompt processing through stream closure. These clocks exclude server startup, tokenization, warm-up and reset. Each column uses medians of within-round sums.

| Setting | First tokens, ms | First to last, ms | Complete, ms | Generation tokens/s |
| --- | ---: | ---: | ---: | ---: |
| A | 3,714.49 | 18,810.55 | 22,526.60 | 11.64 |
| B | 3,922.01 | 16,893.30 | 20,778.33 | 12.96 |
| C | 4,223.27 | 16,066.99 | 20,253.76 | 13.63 |

### Paired comparisons

Ratios divide the left time by the right time in each round before taking the median. Above one favors the right setting. Wins, order splits, the ratio of summed times and the lowest individual chat ratio all refer to generation.

| Pair | First token | Complete | Generation | Wins | Left first | Right first | Overall | Lowest chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A/B | 0.9533× | 1.0807× | 1.1254× | 11/12 | 1.0805× | 1.1272× | 1.1095× | 1.0523× |
| A/C | 0.9082× | 1.0743× | 1.1122× | 12/12 | 1.1046× | 1.1365× | 1.1398× | 1.0471× |
| B/C | 0.9226× | 1.0244× | 1.0280× | 9/12 | 1.0485× | 1.0176× | 1.0273× | 1.0042× |

### Follow-up decision

The primary comparison is B/C. The separate A/C condition permits up to a small loss against direct generation. Decisions use unrounded ratios.

| Condition | Result |
| --- | --- |
| Pairing in every C round | Pass |
| B/C generation > 1.03× | Miss |
| At least 9 wins | Pass |
| B/C > 1× with B first | Pass |
| B/C > 1× with C first | Pass |
| Summed B/C > 1.01× | Pass |
| Every chat B/C ≥ 0.97× | Pass |
| B/C complete ≥ 1× | Pass |
| A/C complete ≥ 0.98× | Pass |

### Individual chats

The three cost columns give median milliseconds per generated token after the first. Outputs count all delivered tokens, including any end token.

| Chat | Outputs | A | B | C | B/C generation | B/C complete | A/C generation | A/C complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| advice | 84 | 85.514 | 80.707 | 79.559 | 1.0042× | 0.9965× | 1.0471× | 1.0442× |
| python | 26 | 87.633 | 74.673 | 71.363 | 1.0548× | 1.0231× | 1.2072× | 1.1228× |
| records | 55 | 85.124 | 71.840 | 68.129 | 1.0529× | 1.0537× | 1.2287× | 1.1471× |
| translation | 58 | 91.114 | 76.641 | 71.288 | 1.0619× | 1.0336× | 1.2065× | 1.1506× |

### Cost per confirmed token

Each window delivers the target choice and, on a match, possibly a bonus token. An unused bonus after an end token earns no credit. Window cost adds draft and verification time before dividing by deliveries. It excludes the first prediction and any final direct step. Moving a cache update can shift time between timers.

| Chat | Arm | Accepted / offered | Unused bonuses | Paired updates | Tokens/window | Draft ms/window | Verify ms/window | Window ms/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| advice | B | 30 / 53 | 0 | 0 | 1.566 | 15.879 | 109.965 | 80.648 |
| advice | C | 30 / 53 | 0 | 29 | 1.566 | 17.978 | 106.865 | 79.509 |
| python | B | 11 / 14 | 0 | 0 | 1.786 | 16.095 | 117.258 | 74.615 |
| python | C | 11 / 14 | 0 | 11 | 1.786 | 18.414 | 107.950 | 71.324 |
| records | B | 26 / 28 | 0 | 0 | 1.929 | 16.897 | 120.241 | 71.798 |
| records | C | 26 / 28 | 0 | 26 | 1.929 | 19.759 | 111.660 | 68.090 |
| translation | B | 24 / 33 | 0 | 0 | 1.727 | 16.697 | 115.546 | 76.590 |
| translation | C | 24 / 33 | 0 | 24 | 1.727 | 18.748 | 104.754 | 71.242 |
| total | B | 91 / 128 | 0 | 0 | 1.711 | 16.334 | 115.580 | 77.078 |
| total | C | 91 / 128 | 0 | 90 | 1.711 | 18.671 | 106.810 | 73.334 |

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
