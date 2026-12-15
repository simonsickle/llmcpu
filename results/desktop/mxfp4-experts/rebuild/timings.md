# MXFP4 expert graph timings

Each row compares the candidate against its controls in the same run. Times are medians of within-round medians in milliseconds. Ratios are medians of paired control times divided by candidate times. Values above one favor the candidate. Parentheses show faster pairs. Only the mapped comparison has matching FP32 arithmetic.

| Run | Banks | Inputs | Mapped ms | Packed ms | Candidate ms | vs mapped | vs packed |
|---|---:|---:|---:|---:|---:|---:|---:|
| [single](raw/single/banks1.jsonl) | 1 | 1 | 0.52840 | 0.41513 | 0.39022 | 1.3584× (12/12) | 1.0636× (11/12) |
| [single](raw/single/banks1.jsonl) | 1 | 4 | 0.43599 | 0.25414 | 0.25488 | 1.6741× (12/12) | 1.0196× (7/12) |
| [single](raw/single/banks8.jsonl) | 8 | 1 | 0.67337 | 0.51564 | 0.63628 | 1.0626× (11/12) | 0.8014× (1/12) |
| [single](raw/single/banks8.jsonl) | 8 | 4 | 0.67715 | 0.50469 | 0.62586 | 1.0924× (12/12) | 0.8180× (3/12) |
| [dual](raw/dual/banks1.jsonl) | 1 | 1 | 0.55575 | 0.42441 | 0.38857 | 1.4361× (12/12) | 1.0854× (12/12) |
| [dual](raw/dual/banks1.jsonl) | 1 | 4 | 0.55934 | 0.42696 | 0.38700 | 1.4290× (11/12) | 1.1030× (11/12) |
| [dual](raw/dual/banks8.jsonl) | 8 | 1 | 0.76235 | 0.61168 | 0.57573 | 1.3273× (12/12) | 1.0730× (9/12) |
| [dual](raw/dual/banks8.jsonl) | 8 | 4 | 0.73819 | 0.56331 | 0.51515 | 1.3884× (12/12) | 1.0607× (10/12) |
| [confirm](raw/confirm/banks1.jsonl) | 1 | 1 | 0.55445 | 0.42386 | 0.38928 | 1.4326× (24/24) | 1.0895× (23/24) |
| [confirm](raw/confirm/banks1.jsonl) | 1 | 4 | 0.55036 | 0.42407 | 0.38824 | 1.4325× (24/24) | 1.0922× (22/24) |
| [confirm](raw/confirm/banks8.jsonl) | 8 | 1 | 0.70602 | 0.58225 | 0.55905 | 1.2475× (24/24) | 1.0545× (16/24) |
| [confirm](raw/confirm/banks8.jsonl) | 8 | 4 | 0.62049 | 0.56198 | 0.52782 | 1.2157× (23/24) | 1.0319× (15/24) |

## Estimated cost of two shared projections and one distinct projection

Each arm contributes twice its one-input time plus its four-input time in a given round. The two rightmost columns split the mapped comparison by arm order. The experiment times each graph separately.

| Run | Banks | vs mapped | Mapped before candidate | Candidate before mapped |
|---|---:|---:|---:|---:|
| single | 1 | 1.4633× (12/12) | 1.4065× (6/6) | 1.5047× (6/6) |
| single | 8 | 1.0849× (11/12) | 1.0849× (5/6) | 1.1083× (6/6) |
| dual | 1 | 1.4267× (12/12) | 1.4674× (6/6) | 1.4129× (6/6) |
| dual | 8 | 1.3444× (12/12) | 1.3308× (6/6) | 1.4044× (6/6) |
| confirm | 1 | 1.4316× (24/24) | 1.4480× (12/12) | 1.4316× (12/12) |
| confirm | 8 | 1.2039× (24/24) | 1.2151× (12/12) | 1.1971× (12/12) |

## Packed control

Number of different FP32 outputs in one reference sweep using the same synthetic values. The counts agree across the separate runs. Repeated comparisons are excluded.

| Banks | Inputs | Different output rows |
|---:|---:|---:|
| 1 | 1 | 9,924 / 11,520 |
| 1 | 4 | 9,970 / 11,520 |
| 8 | 1 | 79,555 / 92,160 |
| 8 | 4 | 79,689 / 92,160 |
