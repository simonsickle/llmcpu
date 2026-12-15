# MXFP4 expert graph timings

Each row compares the candidate against its controls in the same run. Times are medians of within-round medians in milliseconds. Ratios are medians of paired control times divided by candidate times. Values above one favor the candidate. Parentheses show faster pairs. Only the mapped comparison has matching FP32 arithmetic.

| Run | Banks | Inputs | Mapped ms | Packed ms | Candidate ms | vs mapped | vs packed |
|---|---:|---:|---:|---:|---:|---:|---:|
| [single](raw/single/banks1.jsonl) | 1 | 1 | 0.56790 | 0.42395 | 0.42208 | 1.3671× (12/12) | 1.0118× (6/12) |
| [single](raw/single/banks1.jsonl) | 1 | 4 | 0.58873 | 0.42335 | 0.41424 | 1.4092× (12/12) | 1.0228× (9/12) |
| [single](raw/single/banks8.jsonl) | 8 | 1 | 0.65870 | 0.54590 | 0.61587 | 1.0982× (11/12) | 0.8866× (0/12) |
| [single](raw/single/banks8.jsonl) | 8 | 4 | 0.67526 | 0.53710 | 0.62080 | 1.0911× (11/12) | 0.8728× (0/12) |
| [dual](raw/dual/banks1.jsonl) | 1 | 1 | 0.54398 | 0.42539 | 0.38531 | 1.4295× (12/12) | 1.0961× (12/12) |
| [dual](raw/dual/banks1.jsonl) | 1 | 4 | 0.54184 | 0.42305 | 0.38661 | 1.3920× (12/12) | 1.0984× (12/12) |
| [dual](raw/dual/banks8.jsonl) | 8 | 1 | 0.66044 | 0.51677 | 0.50407 | 1.3142× (11/12) | 1.0402× (9/12) |
| [dual](raw/dual/banks8.jsonl) | 8 | 4 | 0.63829 | 0.50427 | 0.49478 | 1.3029× (11/12) | 1.0152× (8/12) |
| [confirm](raw/confirm/banks1.jsonl) | 1 | 1 | 0.55181 | 0.42308 | 0.38912 | 1.4459× (24/24) | 1.0954× (21/24) |
| [confirm](raw/confirm/banks1.jsonl) | 1 | 4 | 0.55594 | 0.42365 | 0.39005 | 1.4266× (24/24) | 1.0878× (21/24) |
| [confirm](raw/confirm/banks8.jsonl) | 8 | 1 | 0.69656 | 0.53214 | 0.51371 | 1.3430× (24/24) | 1.0308× (20/24) |
| [confirm](raw/confirm/banks8.jsonl) | 8 | 4 | 0.68077 | 0.52698 | 0.50991 | 1.3459× (24/24) | 1.0370× (22/24) |

## Estimated cost of two shared projections and one distinct projection

Each arm contributes twice its one-input time plus its four-input time in a given round. The two rightmost columns split the mapped comparison by arm order. The experiment times each graph separately.

| Run | Banks | vs mapped | Mapped before candidate | Candidate before mapped |
|---|---:|---:|---:|---:|
| single | 1 | 1.3904× (12/12) | 1.4044× (6/6) | 1.3745× (6/6) |
| single | 8 | 1.0974× (11/12) | 1.0995× (5/6) | 1.0937× (6/6) |
| dual | 1 | 1.4334× (12/12) | 1.4543× (6/6) | 1.4103× (6/6) |
| dual | 8 | 1.3160× (12/12) | 1.3176× (6/6) | 1.2699× (6/6) |
| confirm | 1 | 1.4390× (24/24) | 1.4532× (12/12) | 1.4368× (12/12) |
| confirm | 8 | 1.3373× (24/24) | 1.3326× (12/12) | 1.3421× (12/12) |

## Packed control

Number of different FP32 outputs in one reference sweep using the same synthetic values. The counts agree across the separate runs. Repeated comparisons are excluded.

| Banks | Inputs | Different output rows |
|---:|---:|---:|
| 1 | 1 | 9,924 / 11,520 |
| 1 | 4 | 9,970 / 11,520 |
| 8 | 1 | 79,555 / 92,160 |
| 8 | 4 | 79,689 / 92,160 |
