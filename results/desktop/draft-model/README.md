# One-token drafts for Qwen3 on the CPU

[Run locally](../../../DESKTOP.md#use-a-smaller-local-model-for-proposals) · [Setup and decision rule](two/README.md) · [Natural chat results](two/paired/chat/summary.md)

The [expected progress calculation in STBLarge §4.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) motivated these CPU tests. Like the [lookup experiment](../row-forecast.md#how-many-guesses-to-check), they measure how much output the target can confirm in one pass. Here a separate small model proposes a token, and the proposal limit stays fixed.

## How much can one neural proposal cost?

The [cost per confirmed token](two/README.md#cost-per-confirmed-token) applies when a second model supplies the guess. In a [Qwen3 check](two/summary.md), a 0.6B model suggested one token at a time to a 4B model. Each verification commits the target's choice. A match lets the target also commit the next token in the same pass. The average number committed per pass is therefore one plus the acceptance rate.

| Continuation | Accepted / offered | Tokens per check | Target calls / direct | Matches followed by another check |
| --- | ---: | ---: | ---: | ---: |
| Database advice | 16 / 30 | 1.53 | 32 / 48 | 15 |
| Python function | 23 / 23 | 2.00 | 25 / 48 | 22 |
| Repeated passage | 23 / 23 | 2.00 | 25 / 48 | 22 |
| All three | 62 / 76 | 1.82 | 82 / 144 | 59 |

The table leaves out the warm-up and reset in the [recorded decisions](two/captures.json). Target calls include each prompt's first prediction and a final token generated alone. The three continuations matched direct generation on all 21,878,784 vocabulary scores per setting. AVX-512 and forced AVX2 gave the same decisions with and without the two-input optimization. The three short, fixed-length continuations measure agreement on these inputs only.

For the database advice, a proposal and its verification together must cost less on average than **1.53 ordinary token steps** to save time on the proposed positions. The two other continuations allow almost a third more time per check. Processing the prompt in the smaller model adds a separate cost.

## Handling an accepted proposal

After a match, the target has cached the accepted proposal. The small model still needs to cache it. In 59 cases, it could process this token together with the next input. The remaining three matches have no later proposal in the same request. Combining the two inputs would save a separate pass at the expense of a wider calculation. Compare the full time per committed token, including this cache update, before choosing a draft method.

In the [one-token Qwen3 trial](two/summary.md#individual-requests), the database continuation took 96.7 ms per generated token with the smaller model and ordinary two-input products, compared with 94.6 ms for direct four-row generation. With split weight streams the continuation took 90.3 ms per token with the same 16 matches. The two implementations had identical acceptance and opposite outcomes against direct decoding. The paired improvement with split streams was 1.05× on this request, compared with 1.41× on code and 1.32× on copying. [Try the settings](../../../DESKTOP.md#use-a-smaller-local-model-for-proposals) on a local model.

A [separate six-round test](two/paired/summary.md) combined all 59 eligible cache updates in every round. It reproduced the original draft decisions and target scores on both CPU paths. The first-to-last interval improved against direct four-row generation in six of six rounds. Against the existing one-token draft, pairing won four of six with a median paired speedup of 1.111×. When the paired version ran first, the ratio was 0.996×. This missed the [timing rule](two/paired/README.md#timing-rule-fixed-in-advance). The patch remains experimental.

The [independent follow-up](two/paired/chat/summary.md) used four new chat questions and natural stopping. Combining 90 cache updates improved generation in nine of twelve rounds with a median paired ratio of 1.028×, short of the 1.03× threshold. The ordinary one-token draft with split verification beat direct four-row generation in 11 of 12 rounds. It reached 1.125× during generation and 1.081× for complete requests, excluding startup. The answers matched the direct model, including the Markdown fences that failed the Python formatting check.
