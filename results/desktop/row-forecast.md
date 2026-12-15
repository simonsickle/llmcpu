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

## How many guesses to check

The optional [lookup controller](../../src/desktop/lookup_budget.hpp) uses the expected-progress idea in [STBLarge §4.4](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf). The CPU estimates the extra cost of checking another position from completed passes. The chance of a longer prefix surviving comes from recent accepted runs and the first rejection. Work after a rejection is unobserved. Verified token IDs identify any replayed mismatch. A clean probe can reopen the full window.

This experiment applies to single-sequence, greedy CPU lookup with ordered verification. It leaves aligned candidates unchanged. In the Qwen2.5 run it trimmed the copy and reverse-sort windows. The respective median speedups relative to the new planner were **0.90×** and **1.02×**. Timing changed even on runs that retained every candidate. The controller stays off by default. Set `LLMCPU_LOOKUP_BUDGET=1` before launch to try it.

## Reproduce

After [building the desktop runtime and quantizing q15](avx512.md#reproduce-on-linux), run from the repository root. Adjust the CPU mask for your machine.

```sh
python scripts/bench_rows.py models/q15/q4_k_m.gguf --threads 3 --mask 0x15 \
    --steps 256 --include-budget --out local-runs/q15-rows.json
python scripts/fetch_desktop.py qwen3-4b
python scripts/bench_rows.py qwen3-4b --threads 3 --mask 0x15 --steps 256 --out local-runs/q3-4b-rows.json
```

The [test prompts and strict answer checks](../../scripts/bench_rows.py) are fixed. The code check compares text without executing the model's output. The test stops if an answer changes between modes or a forecast appears on a control request.
