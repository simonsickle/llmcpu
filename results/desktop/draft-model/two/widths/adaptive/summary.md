# Choosing the Qwen3 draft length during each answer

[Method](README.md) · [Statistics](captures.json) · [Server](build.json) · [Native checks](native.log) · [Previous fixed limits](../summary.md)

Qwen3 4B generates directly in A. The 0.6B model proposes up to one token in B, up to three in C and either one or three in D. D starts each answer with one guess and estimates the next length from the last 16 observed results. C and D both enable the four-input AVX-512 kernel. All four settings use the same model files for the target and allow natural stops.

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
