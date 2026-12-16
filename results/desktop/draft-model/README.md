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

## Choosing between one and three guesses

In an [eight-round comparison](two/widths/summary.md) we asked the same four questions with direct decoding, one guess, three guesses, or three guesses plus the four-input AVX-512 kernel. All draft settings enabled the two-input kernel. The table compares one guess with three plus the four-input kernel. The model answered with exactly the same tokens and scores on both CPU paths. The 223 output IDs per round include the four end tokens. Excluding the first token of each answer leaves 219 IDs to generate.

| Chat | Checks with one guess | Checks with three | Three-guess checks delivering only one token | Break-even cost per check | Generation ratio | Three wins | Complete ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bread advice | 53 | 42 | 17 | 1.26× | 0.858× | 2/8 | 0.858× |
| Python | 14 | 8 | 1 | 1.75× | 1.149× | 6/8 | 1.164× |
| JSON | 28 | 15 | 2 | 1.87× | 1.265× | 7/8 | 1.199× |
| Translation | 33 | 21 | 7 | 1.57× | 0.987× | 4/8 | 1.002× |
| All four | 128 | 86 | 27 | 1.49× | 1.027× | 5/8 | 1.026× |

A check here includes making the guesses and verifying them. To break even on the JSON request, the average three-guess check could cost up to 28/15 times as much as a one-guess check. Thirteen of its 15 checks returned all four tokens. On bread advice only five of 42 did. The [startup control](two/widths/startup.log) also showed why kernel messages alone cannot count these checks. The server runs a two-token rollback test before the first question.

Generation ratios compare time from the first token to the last. Complete ratios include prompt evaluation and stream closure. Both divide one-guess time by three-guess time within a round, then take the median. Above one favors three. These clocks exclude server startup. Across all four chats, adding the four-input kernel with the limit held at three improved generation by a median 1.044× and won five of eight pairs. The [preset criteria](two/widths/summary.md#decision-for-three-proposals-with-the-four-input-kernel) required at least six wins and guarded against slowdowns on individual questions. Keep one guess as the starting point. For predictable output, [try the three-guess command](two/widths/README.md#what-changes) with your own prompts.

## Adapting the number of guesses

Would the last few guesses help us choose the next batch? The [adaptive trial](two/widths/adaptive/summary.md) tested four new chats with Qwen3 4B and a 0.6B draft. It starts with one guess. When the recent acceptance rate is high enough, it tries three. The [decision rule](two/widths/adaptive/README.md) estimates how many tokens each width can deliver for the time it costs. It uses only outcomes from the current answer.

All four settings returned the same tokens and scores on each CPU path. During generation, the adaptive method reached 1.074× the speed of direct decoding and 1.044× the speed of always asking for three guesses. Against one guess, the ratio was 1.008× with four wins in eight pairs. On the advice question that ratio fell to 0.931×. The adaptive method missed the [criteria for adoption](two/widths/adaptive/summary.md#decision-for-adaptive-proposals). Keep one guess as the starting point for mixed work.

These results cover generation on an already running server. The first predictions arrived later with draft models. Including prompt processing and stream closure, the adaptive method reached 1.033× the speed of direct decoding and 1.004× the speed of one guess.
