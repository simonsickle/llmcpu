# Checking one or three Qwen3 proposals at a time

[Method and rule](README.md) · [Measurements](captures.json) · [Server](../../../avx512/q4-decode/four-inputs/serve/build.json) · [Earlier chats](../paired/chat/summary.md)

A generates directly with Qwen3 4B. B lets Qwen3 0.6B propose one token. C raises the limit to three proposals. D also enables the four-input AVX-512 kernel. B, C and D all request the two-input kernel for single proposals. All settings allow natural stops and request four-row decoding.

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
