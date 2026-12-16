# Predicting repeated output from the input rows

[RowForecast](../../src/desktop/row_forecast.hpp) learns a format from a request's own answer. Suppose the first three input fields are `oak`, `ash` and `birch`. If the model writes `get_oak("oak")`, `get_ash("ash")` and the beginning of `get_birch`, there are two complete transitions to compare. When the field positions and the intervening bytes agree, the planner fills in later names. Shared words, punctuation, indentation and newlines come from the model. It needs no template file.

Every token is checked by the target model. The planner can repair an alignment if token boundaries differ but both spans produce the same bytes. A mismatch in the text declines the repair. The planner learns from at most the first 512 emitted tokens, on at most 2,048 source rows of eight fields each. Source text, predictions and verification history stay local to the request. Use `--draft splice` or `--draft extrapolate` to opt in. `LLMCPU_SOURCE=0` retains the earlier predictor.

## End-to-end Qwen2.5 1.5B Instruct

[Four rotated rounds](avx512/rows-q15.json) on the [same Q4_K_M GGUF](avx512.md#full-score-checks) and three-worker EPYC VM. Temperature zero, 2,048-token context, natural stopping up to 256 generated tokens, and a proposal limit of 127. Each server launch includes a short warm-up and the same question again at the end. The six tasks rotate order too. Prompt caching and reusable checkpoints are disabled. Each time includes the full prompt and generation in a warm process. Setup is excluded.

**All 96 task outputs matched direct decoding**, including the complete delivered-token digests, text, finish reasons and lengths. All six tasks stopped naturally. Only the CSV response passed the strict instruction check on this model. The comparisons include incorrect answers and slowdowns. A faster answer does not imply a better answer.

| Task | IDs | Direct (s) | Earlier splice (s) | New splice (s) | Accepted / offered | New vs direct | Strict check |
|---|---:|---:|---:|---:|---:|---:|---|
| List to JSON | 125 | 4.781 | 4.784 | 2.155 | 99 / 99 | 1.98× | Markdown fences |
| Semicolon-separated rows to CSV | 136 | 5.616 | 5.729 | 2.584 | 118 / 131 | 2.13× | Passed |
| Print statements | 70 | 2.757 | 1.479 | 1.144 | 60 / 60 | 2.30× | Printed the names directly |
| Copy a passage | 72 | 3.101 | 2.767 | 2.846 | 38 / 151 | 1.11× | Reworded the passage |
| Reverse sort | 34 | 1.484 | 1.504 | 1.482 | 16 / 70 | 0.91× | Wrong order |
| Python getters | 115 | 4.631 | 4.418 | 2.403 | 82 / 83 | 1.93× | Markdown fences |

Times are medians. The last ratio is the median of the four paired time ratios. Acceptance counts show the first round of the new splice path and include fallback guesses. The JSON contains every run, the model's actual answers and all verification batch widths. In the first round, the earlier planner had accepted zero guesses on the list, two on the CSV conversion and zero on the getters.

## Qwen3 4B Instruct 2507

The [three-round run](avx512/rows-q3-4b.json) uses the same prompts and limits with the [4B Q4_K_M](avx512/qwen3-4b.json). It compares direct decoding, the earlier splice path and the new predictor. The optional cost experiment is excluded. All 54 outputs matched their corresponding direct result. Three tasks passed the strict check. Print statements had a median latency of 4.93 seconds, down from 9.87 seconds. The copy task was already fast with the earlier planner.

| Task | IDs | Direct (s) | Earlier splice (s) | New splice (s) | Accepted / offered | New vs direct | Strict check |
|---|---:|---:|---:|---:|---:|---:|---|
| List to JSON | 72 | 6.440 | 7.248 | 3.202 | 60 / 60 | 1.96× | All entries on one line |
| Semicolon-separated rows to CSV | 136 | 12.278 | 13.985 | 6.507 | 121 / 121 | 1.80× | Passed |
| Print statements | 119 | 9.867 | 10.859 | 4.931 | 99 / 99 | 2.04× | Passed |
| Copy a passage | 77 | 7.203 | 3.214 | 3.179 | 73 / 73 | 2.25× | Passed |
| Reverse sort | 256 | 21.833 | 20.200 | 20.774 | 0 / 0 | 1.01× | Hit token limit |
| Python getters | 101 | 8.724 | 8.778 | 5.402 | 73 / 73 | 1.68× | Single-line functions |

## Making the first prediction earlier

A second experiment tested two changes to the row and copy proposals. After a single observed row transition, the planner can now try at most 15 tokens toward the start of the third row. It requires three distinct anchors and an exact round trip through the tokenizer. Long guesses still require the full two-transition check. On a literal copy the first guess is shorter. After a mismatch the planner looks near its last confirmed position for a unique matching sequence of tokens. It advances this position only from actual output.

Both models ran four complete rotations with the same worker, context and output limits as above. The four methods were direct decoding, the original splice method, the two-transition predictor and the predictor with both changes. Across 192 task responses and 64 warm-up or reset checks, every method matched direct decoding on text, token digest, length and finish reason. The strict task checks were unchanged. Times are seconds per complete request, including prompt processing. Each speedup is the median of four within-round ratios.

| Model | Task | Original row predictor (s) | Earlier guesses (s) | Accepted / offered | vs original row predictor | vs direct | Strict check |
|---|---|---:|---:|---:|---:|---:|---|
| [Qwen2.5 1.5B](avx512/rows-q15-early.json) | List to JSON | 2.309 | 2.263 | 106 / 106 | 1.01× | 2.04× | Failed |
| [Qwen2.5 1.5B](avx512/rows-q15-early.json) | CSV | 2.808 | 2.962 | 124 / 136 | 1.00× | 1.97× | Passed |
| [Qwen2.5 1.5B](avx512/rows-q15-early.json) | Python print statements | 1.424 | 1.423 | 62 / 62 | 0.99× | 2.01× | Failed |
| [Qwen2.5 1.5B](avx512/rows-q15-early.json) | Copy passage | 2.936 | 2.445 | 39 / 73 | 1.25× | 1.24× | Failed |
| [Qwen2.5 1.5B](avx512/rows-q15-early.json) | Reverse sort | 1.599 | 1.698 | 17 / 71 | 0.98× | 0.91× | Failed |
| [Qwen2.5 1.5B](avx512/rows-q15-early.json) | Python getters | 2.492 | 2.043 | 93 / 93 | 1.20× | 2.07× | Failed |
| [Qwen3 4B](avx512/rows-q3-4b-early.json) | List to JSON | 3.787 | 3.895 | 62 / 62 | 0.99× | 1.77× | Failed |
| [Qwen3 4B](avx512/rows-q3-4b-early.json) | CSV | 7.247 | 6.763 | 127 / 127 | 1.05× | 2.14× | Passed |
| [Qwen3 4B](avx512/rows-q3-4b-early.json) | Python print statements | 5.282 | 4.728 | 106 / 106 | 1.13× | 2.39× | Passed |
| [Qwen3 4B](avx512/rows-q3-4b-early.json) | Copy passage | 3.545 | 3.382 | 73 / 73 | 1.04× | 2.22× | Passed |
| [Qwen3 4B](avx512/rows-q3-4b-early.json) | Reverse sort | 22.599 | 23.157 | 0 / 0 | 1.00× | 0.99× | Token limit |
| [Qwen3 4B](avx512/rows-q3-4b-early.json) | Python getters | 5.528 | 4.354 | 84 / 84 | 1.17× | 2.25× | Failed |

The earlier guesses now run when using `--draft splice` or `--draft extrapolate`. Direct decoding is unchanged. The median speedup over the previous row predictor for the total time across all six requests was 1.08× on Qwen2.5 and 1.03× on Qwen3. On the three Qwen3 tasks that passed the strict checks, the median speedup of the combined time was 1.06× over the previous row predictor and 2.18× over direct decoding. Qwen2.5's only passing task, CSV, was effectively tied between predictors.

The new copy strategy reduced proposals on the Qwen2.5 paraphrase from 151 to 73 while accepting 39, one more than before. The Qwen3 copy remained exact with 73 accepted guesses out of 73. Its reverse sort offered nothing and hit the 256-token cap. All answers matched the earlier benchmark on each model.

Use `LLMCPU_ROW_PROBE=0` or `LLMCPU_COPY_REJOIN=0` to disable the individual changes. Set both to zero to reproduce the two-transition method alone.

## How many guesses to check

The optional [lookup controller](../../src/desktop/lookup_budget.hpp) uses the expected-progress idea in [STBLarge §4.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf). The CPU estimates the extra cost of checking another position from completed passes. The chance of a longer prefix surviving comes from recent accepted runs and the first rejection. Work after a rejection is unobserved. Verified token IDs identify any replayed mismatch. A clean probe can reopen the full window.

This experiment applies to single-sequence, greedy CPU lookup with ordered verification. It leaves aligned candidates unchanged. In the Qwen2.5 run it trimmed the copy and reverse-sort windows. The respective median speedups relative to the new planner were **0.90×** and **1.02×**. Timing changed even on runs that retained every candidate. The controller stays off by default. Set `LLMCPU_LOOKUP_BUDGET=1` before launch to try it.

### How much can one neural proposal cost?

The same [cost per confirmed token](draft-model/two/README.md#cost-per-confirmed-token) applies when a second model supplies the guess. In a [Qwen3 check](draft-model/two/summary.md), a 0.6B model suggested one token at a time to a 4B model. Each verification commits the target's choice. A match lets the target also commit the next token in the same pass. The average number committed per pass is therefore one plus the acceptance rate.

| Continuation | Accepted / offered | Tokens per check | Target calls / direct | Matches followed by another check |
| --- | ---: | ---: | ---: | ---: |
| Database advice | 16 / 30 | 1.53 | 32 / 48 | 15 |
| Python function | 23 / 23 | 2.00 | 25 / 48 | 22 |
| Repeated passage | 23 / 23 | 2.00 | 25 / 48 | 22 |
| All three | 62 / 76 | 1.82 | 82 / 144 | 59 |

The table leaves out the warm-up and reset in the [recorded decisions](draft-model/two/captures.json). Target calls include each prompt's first prediction and a final token generated alone. The three continuations matched direct generation on all 21,878,784 vocabulary scores per setting. AVX-512 and forced AVX2 gave the same decisions with and without the two-input optimization. The three short, fixed-length continuations measure agreement on these inputs only.

For the database advice, a proposal and its verification together must cost less on average than **1.53 ordinary token steps** to save time on the proposed positions. The two other continuations allow almost a third more time per check. Processing the prompt in the smaller model adds a separate cost.

After a match, the target has cached the accepted proposal. The small model still needs to cache it. In 59 cases, it could process this token together with the next input. The remaining three matches have no later proposal in the same request. Combining the two inputs would save a separate pass at the expense of a wider calculation. Compare the full time per committed token, including this cache update, before choosing a draft method.

In the [one-token Qwen3 trial](draft-model/two/summary.md#individual-requests), the database continuation took 96.7 ms per generated token with the smaller model and ordinary two-input products, compared with 94.6 ms for direct four-row generation. With split weight streams the continuation took 90.3 ms per token with the same 16 matches. The two implementations had identical acceptance and opposite outcomes against direct decoding. The paired improvement with split streams was 1.05× on this request, compared with 1.41× on code and 1.32× on copying. [Try the settings](../../DESKTOP.md#use-a-smaller-local-model-for-proposals) on a local model.

A [separate six-round test](draft-model/two/paired/summary.md) combined all 59 eligible cache updates in every round. It reproduced the original draft decisions and target scores on both CPU paths. The first-to-last interval improved against direct four-row generation in six of six rounds. Against the existing one-token draft, pairing won four of six with a median paired speedup of 1.111×. When the paired version ran first, the ratio was 0.996×. This missed the [timing rule](draft-model/two/paired/README.md#timing-rule-fixed-in-advance). The patch remains experimental.

## Reproduce

After [building the desktop runtime and quantizing q15](avx512.md#reproduce-on-linux), run from the repository root. Adjust the CPU mask for your machine.

```sh
python scripts/bench_rows.py models/q15/q4_k_m.gguf --threads 3 --mask 0x15 \
    --steps 256 --include-budget --out local-runs/q15-rows.json
python scripts/fetch_desktop.py qwen3-4b
python scripts/bench_rows.py qwen3-4b --threads 3 --mask 0x15 --steps 256 --out local-runs/q3-4b-rows.json
```

Add `--include-early --rounds 4` to both benchmark commands, omit `--include-budget` and choose fresh files to reproduce the four-method comparison.

The [test prompts and strict answer checks](../../scripts/bench_rows.py) are fixed. The code check compares text without executing the model's output. The test stops if an answer changes between modes or a forecast appears on a control request.
