# How many guesses have to be correct?

The CPU generates a fixed-length response with greedy decoding and no prefix reuse. A diagnostic pass records the actual selected experts. The native checker replays the same input IDs in groups and compares every FP32 vocabulary score with width one. The target processes each position in its original order inside the model. Each group includes one guaranteed token and up to width minus one guesses.

Bytes count each selected projection once per group. Time measures the synchronized target graph including output scores. The columns give the smallest conditional acceptance p at which 1 + p + … + p^(width−1) tokens would cover the extra cost over one ordinary step. Extra work for the predictor and rollback raises the threshold further. A rejected guess can also change the expert set. This is a cost measurement on correct continuations. See [actual elapsed times](latency-budget.md) for full requests with rejections.

Times are medians of per-round means, excluding model load, the prompt and the transfer of logits to the checker. Width order reverses on alternate rounds. The checked score count covers all trials after the first width-one reference.

For warm runs each checker process first evaluates the full sequence at its assigned width, synchronizes, clears sequence memory and starts over from the prompt. This reduces first-touch costs for infrequently used experts. Tuned and packed runs use the extra CPU operators and reversible weight layouts respectively. All widths score the full vocabulary, including the small groups where the low-latency preset can skip losing scores. The measurements isolate verifier costs for known tokens. Live generation also needs a predictor and a strategy for handling rejected guesses.

| Model | Input | Positions | Rounds | Width | Workers | Group ms | ms/position | Score checks | Bytes threshold | Time threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen4 tuned packed warm | 32 | 128 | 2 | 1 | 8 | 57.62 | 57.62 | 31,784,960 | — | — |
| qwen4 tuned packed warm | 32 | 128 | 2 | 2 | 8 | 66.84 | 33.42 | 63,569,920 | 10.2% | 16.0% |
| qwen4 tuned packed warm | 32 | 128 | 2 | 4 | 8 | 89.73 | 22.43 | 63,569,920 | 21.5% | 37.0% |
| qwen4 tuned packed warm | 32 | 128 | 2 | 8 | 8 | 104.19 | 13.02 | 63,569,920 | 33.5% | 44.8% |
| qwen4 tuned packed warm | 32 | 128 | 2 | 16 | 8 | 178.92 | 11.18 | 63,569,920 | 46.1% | 67.9% |
| qwen4 tuned packed warm | 32 | 128 | 2 | 32 | 8 | 327.34 | 10.23 | 63,569,920 | 56.2% | 82.4% |
| qwen4 tuned packed warm | 32 | 128 | 2 | 64 | 8 | 486.59 | 7.60 | 63,569,920 | 64.8% | 88.2% |
| qwen4 tuned packed warm | 32 | 128 | 2 | 128 | 24 | 951.96 | 7.44 | 63,569,920 | 70.2% | 93.9% |
| qwen4 code tuned packed warm | 21 | 128 | 2 | 1 | 8 | 52.00 | 52.00 | 31,784,960 | — | — |
| qwen4 code tuned packed warm | 21 | 128 | 2 | 2 | 8 | 61.26 | 30.63 | 63,569,920 | 10.5% | 17.8% |
| qwen4 code tuned packed warm | 21 | 128 | 2 | 4 | 8 | 80.37 | 20.09 | 63,569,920 | 21.9% | 36.4% |
| qwen4 code tuned packed warm | 21 | 128 | 2 | 8 | 8 | 105.14 | 13.14 | 63,569,920 | 35.2% | 50.8% |
| qwen4 code tuned packed warm | 21 | 128 | 2 | 16 | 8 | 180.12 | 11.26 | 63,569,920 | 48.4% | 71.3% |
| qwen4 code tuned packed warm | 21 | 128 | 2 | 32 | 8 | 298.16 | 9.32 | 63,569,920 | 58.6% | 82.6% |
| qwen4 code tuned packed warm | 21 | 128 | 2 | 64 | 8 | 479.24 | 7.49 | 63,569,920 | 66.0% | 89.2% |
| qwen4 code tuned packed warm | 21 | 128 | 2 | 128 | 24 | 923.98 | 7.22 | 63,569,920 | 71.5% | 94.4% |
