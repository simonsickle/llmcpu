# Combining draft inputs on four new Qwen3 chats

[Method and rule](README.md) · [Measurements](captures.json) · [Server](../build.json) · [Previous trial](../summary.md)

A generates directly with Qwen3 4B. B adds a Qwen3 0.6B draft with immediate cache updates. C combines eligible updates with the next prediction. All three allow natural stops.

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
