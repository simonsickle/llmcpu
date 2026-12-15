# Reusing complete 256-token prompt blocks

Three CPU workers used guest CPUs 0, 2 and 4, a single 2,048-token slot and 256-token microbatches. Fresh recomputes each prompt. Blocks reuses only a common prefix ending at a complete block strictly before the last token of both prompts. Automatic allows the server’s standard longest prefix, including decoded answer tokens that happen to match. Each server starts with one uncached request.

The directory sequence asks eight questions about a shared staff list. The boundary sequence uses nested prefixes of one longer text. Inputs are pretokenized. The test measures consistency with a fresh completion. It does not grade the answers for factual accuracy.

Score runs compare the generated IDs, text hashes and full-vocabulary FP32 row hashes before sampling at each output step. Positions before the final prompt token are outside that comparison. Automatic is a separate control. After a different generated ID, later score differences can reflect different histories.

## qwen3-0.6b · mapped · directory · AVX-512 VNNI · 8 outputs

Blocks reused **7,168 of 7,619 later input tokens**. All 64 output IDs, 8 text digests and 64 score-row digests matched fresh. Each row covers 151,936 scores, or 9,723,904 values across the comparison.

Automatic reused 7,574 tokens. Compared with fresh, 7/8 first score rows, 56/64 total score rows, 0/64 output IDs and 0/8 text digests differed.

| Request | Input | Blocks cached | Auto cached | Auto first score changed | Auto score rows changed | Auto IDs changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amina | 1089 | 0 | 0 | 0 | 0 | 0 |
| Clara | 1088 | 1024 | 1082 | 1 | 8 | 0 |
| Vera | 1088 | 1024 | 1082 | 1 | 8 | 0 |
| Jacob | 1088 | 1024 | 1082 | 1 | 8 | 0 |
| Fatima | 1089 | 1024 | 1082 | 1 | 8 | 0 |
| Willem | 1089 | 1024 | 1082 | 1 | 8 | 0 |
| Ingrid | 1089 | 1024 | 1082 | 1 | 8 | 0 |
| Bruno | 1088 | 1024 | 1082 | 1 | 8 | 0 |

Proof SHA-256 is `9a4880dd5aaf038452671b7c8a3b6f48ce61fc446f65d40315a8c524ac8eee66`.

## Scope

The checker recomputes the cache boundaries from the recorded token IDs and checks the order and arithmetic of each launch. The model and executable hashes identify the study inputs. Offline validation cannot retokenize text, recover logits or delivered streams, confirm physical affinity, or establish the same behavior on another host.
