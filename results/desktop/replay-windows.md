# How many guesses have to be correct?

The CPU generates a fixed-length response with greedy decoding and no prefix reuse. A diagnostic pass records the actual selected experts. The native checker replays the same input IDs in groups and compares every FP32 vocabulary score with width one. The target processes each position in its original order inside the model. Each group includes one guaranteed token and up to width minus one guesses.

Bytes count each selected projection once per group. Time measures the synchronized target graph including output scores. The columns give the smallest conditional acceptance p at which 1 + p + … + p^(width−1) tokens would cover the extra cost over one ordinary step. Extra work for the predictor and rollback raises the threshold further. A rejected guess can also change the expert set. This is a cost measurement on correct continuations. See [actual elapsed times](latency-budget.md) for full requests with rejections.

Times are medians of per-round means, excluding model load, the prompt and the transfer of logits to the checker. Width order reverses on alternate rounds. The checked score count covers all trials after the first width-one reference.

| Model | Input | Positions | Rounds | Width | Workers | Group ms | ms/position | Score checks | Bytes threshold | Time threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inkling2 | 128 | 64 | 2 | 1 | 8 | 57.19 | 57.19 | 12,803,712 | — | — |
| inkling2 | 128 | 64 | 2 | 2 | 8 | 84.25 | 42.13 | 25,607,424 | 35.3% | 47.3% |
| inkling2 | 128 | 64 | 2 | 4 | 8 | 118.25 | 29.56 | 25,607,424 | 50.1% | 56.6% |
| inkling2 | 128 | 64 | 2 | 8 | 24 | 189.59 | 23.70 | 25,607,424 | 62.7% | 72.0% |
| inkling2 | 128 | 64 | 2 | 16 | 24 | 299.75 | 18.73 | 25,607,424 | 70.9% | 81.7% |
| qwen38 | 128 | 64 | 2 | 1 | 12 | 203.71 | 203.71 | 15,892,480 | — | — |
| qwen38 | 128 | 64 | 2 | 2 | 12 | 219.65 | 109.83 | 31,784,960 | 0.0% | 7.8% |
| qwen38 | 128 | 64 | 2 | 4 | 24 | 231.52 | 57.88 | 31,784,960 | 0.0% | 12.0% |
| qwen38 | 128 | 64 | 2 | 8 | 24 | 297.55 | 37.19 | 31,784,960 | 0.0% | 31.5% |
| qwen38 | 128 | 64 | 2 | 16 | 24 | 485.86 | 30.37 | 31,784,960 | 0.0% | 58.1% |
| qwen4 | 128 | 64 | 2 | 1 | 8 | 52.79 | 52.79 | 15,892,480 | — | — |
| qwen4 | 128 | 64 | 2 | 2 | 8 | 65.27 | 32.64 | 31,784,960 | 9.9% | 23.6% |
| qwen4 | 128 | 64 | 2 | 4 | 8 | 87.20 | 21.80 | 31,784,960 | 21.1% | 41.2% |
| qwen4 | 128 | 64 | 2 | 8 | 8 | 123.54 | 15.44 | 31,784,960 | 34.2% | 57.8% |
| qwen4 | 128 | 64 | 2 | 16 | 8 | 200.88 | 12.55 | 31,784,960 | 46.1% | 73.9% |

[Individual trials and hashes](replay-windows/) cover two runs of each width in opposite orders. Use a profile build and run `scripts/bench_replay.py qwen4 inkling2 qwen38 --input 128 --widths 2 4 8 16 --steps 64 --rounds 2`. The profiling server supplies the actual input IDs and route masks. A separate current logit checker measures time and verifies scores on that sequence. The profiling build contributes no timing samples.
