# Reusing exact expert selections across adjacent tokens

This [routing trace](expert-windows/) covers a 128-token input and 48 greedy outputs. The first prediction comes from the prompt. The other 47 positions supply overlapping windows of real expert choices. The diagnostic server used the pinned model runtime and the CPU weight packs. Its operator timings include trace overhead and come from an earlier CPU build. Only the selections and weight sizes enter this estimate.

For eight positions, sharing expert calls leaves 47.9% of the routed bytes on Qwen4 and 46.4% on Inkling 2. Qwen4 shares more dense weights, so its whole pass needs only 1.49 times the bytes of a single decode step. Inkling needs 2.60 times. On dense Qwen3.8 the model assigns one read per matrix to the whole window. A 0% result there indicates no extra logical weight bytes at zero correct guesses. A real machine still has to calculate every dot product and pay for the predictor.

Reproduce the trace with `scripts/profile_desktop.py qwen4 inkling2 qwen38 --inputs 128 --outputs 48 --matrices` using a profile build. The [report code](../../scripts/report_profile.py) computes the thresholds from the saved totals.

## How much work could several guesses share?

Each window covers consecutive single-token graphs from the actual answer. For each matrix call the direct calculation counts the selected weights once per graph. The grouped calculation counts each selected expert once across the window and each dense matrix once per visit. Visits to a shared layer stay separate. The expert share is the fraction of routed weight bytes remaining. Group GB includes the dense matrices too.

With width w, one token is guaranteed. If each subsequent guess has conditional acceptance p, the expected tokens committed are 1 + p + … + p^(w−1). The last two columns give the mean tokens required and the corresponding p to match direct decoding on weight bytes. This [expert byte model](https://arxiv.org/abs/2610.34440) assumes equal bandwidth. It excludes drafting, rollback, computation, cache effects and the different routes a rejected guess might take. An actual speedup needs a [timed request](latency-budget.md).

| Model | Width | Windows | Expert share | Group GB | Tokens needed | Acceptance needed |
|---|---:|---:|---:|---:|---:|---:|
| inkling2 | 2 | 46 | 79.4% | 4.588 | 1.35 | 34.6% |
| inkling2 | 4 | 44 | 61.7% | 6.353 | 1.86 | 49.6% |
| inkling2 | 8 | 40 | 46.4% | 8.856 | 2.60 | 62.4% |
| inkling2 | 16 | 32 | 31.5% | 11.499 | 3.37 | 70.5% |
| inkling2 | 32 | 16 | 20.4% | 14.515 | 4.26 | 76.5% |
| qwen38 | 2 | 46 | — | 15.811 | 1.00 | 0.0% |
| qwen38 | 4 | 44 | — | 15.811 | 1.00 | 0.0% |
| qwen38 | 8 | 40 | — | 15.811 | 1.00 | 0.0% |
| qwen38 | 16 | 32 | — | 15.811 | 1.00 | 0.0% |
| qwen38 | 32 | 16 | — | 15.811 | 1.00 | 0.0% |
| qwen4 | 2 | 46 | 79.4% | 3.599 | 1.10 | 10.2% |
| qwen4 | 4 | 44 | 62.5% | 4.116 | 1.26 | 20.8% |
| qwen4 | 8 | 40 | 47.9% | 4.869 | 1.49 | 32.9% |
| qwen4 | 16 | 32 | 35.9% | 5.951 | 1.82 | 45.1% |
| qwen4 | 32 | 16 | 25.2% | 7.269 | 2.23 | 55.1% |
