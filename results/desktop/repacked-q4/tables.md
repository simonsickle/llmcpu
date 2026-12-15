# CPU_REPACK graph measurements

Values are median paired time ratios for the prior and two-stream kernels. Above one favors two streams. The columns with milliseconds show separate medians. Each pair uses the same matrix dimensions and the same bank count. MAD is the median absolute deviation of the paired ratios. The text files also give the single-stream results.

## Pilot

[Raw records](pilot/raw.jsonl), [all comparisons](pilot/summary.txt), [guard](pilot/guard.log), [operator trace](pilot/trace.log), [source and executable hashes](pilot/inputs.sha256). Each of 12 rounds used 24 timed graph calls per arm, plus two warm passes over each bank. The three arms checked 54,134,784 values including warmups.

| K × rows | Banks | Prior ms | Two streams ms | Paired | Wins | MAD |
|---|---:|---:|---:|---:|---:|---:|
| 1,536 × 8,960 | 1 | 0.07421 | 0.06107 | 1.2169× | 12/12 | 0.0030 |
| 8,960 × 1,536 | 1 | 0.07502 | 0.06191 | 1.2105× | 11/12 | 0.0047 |
| 2,560 × 9,728 | 1 | 0.13579 | 0.11005 | 1.2319× | 11/12 | 0.0070 |
| 9,728 × 2,560 | 1 | 0.13747 | 0.10565 | 1.2013× | 12/12 | 0.0077 |
| 1,536 × 8,960 | 8 | 0.13801 | 0.11712 | 1.1259× | 12/12 | 0.0359 |
| 8,960 × 1,536 | 8 | 0.16103 | 0.12598 | 1.3056× | 11/12 | 0.0961 |
| 2,560 × 9,728 | 8 | 0.37753 | 0.34704 | 1.1024× | 10/12 | 0.0608 |
| 9,728 × 2,560 | 8 | 0.31197 | 0.24675 | 1.2486× | 12/12 | 0.0354 |

## Confirm

[Raw records](confirm/raw.jsonl), [all comparisons](confirm/summary.txt), [guard](confirm/guard.log), [operator trace](confirm/trace.log), [source and executable hashes](confirm/inputs.sha256). Each of 24 rounds used 48 timed graph calls per arm, plus two warm passes over each bank. The three arms checked 187,011,072 values including warmups.

| K × rows | Banks | Prior ms | Two streams ms | Paired | Wins | MAD |
|---|---:|---:|---:|---:|---:|---:|
| 1,536 × 8,960 | 1 | 0.07450 | 0.06030 | 1.2351× | 23/24 | 0.0065 |
| 8,960 × 1,536 | 1 | 0.07997 | 0.06624 | 1.2075× | 23/24 | 0.0047 |
| 2,560 × 9,728 | 1 | 0.13678 | 0.11148 | 1.2274× | 23/24 | 0.0100 |
| 9,728 × 2,560 | 1 | 0.13656 | 0.11190 | 1.2203× | 22/24 | 0.0167 |
| 1,536 × 8,960 | 8 | 0.17315 | 0.15628 | 1.1014× | 21/24 | 0.0520 |
| 8,960 × 1,536 | 8 | 0.17318 | 0.15263 | 1.1297× | 22/24 | 0.0447 |
| 2,560 × 9,728 | 8 | 0.38663 | 0.36045 | 1.0880× | 21/24 | 0.0691 |
| 9,728 × 2,560 | 8 | 0.45011 | 0.39846 | 1.1053× | 21/24 | 0.0701 |
