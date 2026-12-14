# Attention with a fixed reduction order

A larger verification pool divides attention heads among workers while keeping the key and value boundaries and addition order of single-token decoding. Each test processes a fixed prefix and predetermined continuation tokens. We compare all FP32 vocabulary scores against sequential decoding at every continuation position.

Times include synchronized target graph evaluation and exclude model load, prompt work, drafting, sample selection and piping scores to the checker. These are costs per verified token. The [client tests](../../scripts/bench_desktop.py) include rejected guesses and time to the actual result. Each cell uses the median of per-run totals divided by continuation length. The reference length is one.

| Model | Prefix | Positions | Decode workers | Wide workers | Group | Rounds | Decode ms/token | Wide ms/token | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inkling2 | 248 | 64 | 8 | 24 | 1 | 1 | 56.13 | — | — |
| inkling2 | 248 | 64 | 8 | 24 | 4 | 2 | 31.42 | 30.08 | 1.04× |
| inkling2 | 248 | 64 | 8 | 24 | 8 | 2 | 23.69 | 22.92 | 1.03× |
| inkling2 | 248 | 64 | 8 | 24 | 32 | 2 | 15.15 | 14.70 | 1.03× |
| inkling2 | 509 | 64 | 8 | 24 | 1 | 1 | 56.43 | — | — |
| inkling2 | 509 | 64 | 8 | 24 | 4 | 2 | 32.10 | 31.51 | 1.02× |
| inkling2 | 509 | 64 | 8 | 24 | 8 | 2 | 25.73 | 24.09 | 1.07× |
| inkling2 | 509 | 64 | 8 | 24 | 32 | 2 | 16.35 | 15.51 | 1.05× |
| qwen38 | 248 | 64 | 12 | 24 | 1 | 1 | 204.75 | — | — |
| qwen38 | 248 | 64 | 12 | 24 | 2 | 2 | 110.41 | 105.64 | 1.05× |
| qwen38 | 248 | 64 | 12 | 24 | 4 | 2 | 60.51 | 56.71 | 1.07× |
| qwen38 | 248 | 64 | 12 | 24 | 8 | 2 | 43.37 | 36.32 | 1.19× |
| qwen38 | 248 | 64 | 12 | 24 | 16 | 2 | 36.93 | 28.56 | 1.29× |
| qwen38 | 248 | 64 | 12 | 24 | 32 | 2 | 33.80 | 23.94 | 1.41× |
| qwen38 | 509 | 64 | 12 | 24 | 1 | 1 | 206.00 | — | — |
| qwen38 | 509 | 64 | 12 | 24 | 2 | 2 | 115.43 | 108.44 | 1.06× |
| qwen38 | 509 | 64 | 12 | 24 | 4 | 2 | 61.81 | 57.56 | 1.07× |
| qwen38 | 509 | 64 | 12 | 24 | 8 | 2 | 44.33 | 37.03 | 1.20× |
| qwen38 | 509 | 64 | 12 | 24 | 16 | 2 | 37.92 | 27.72 | 1.37× |
| qwen38 | 509 | 64 | 12 | 24 | 32 | 2 | 35.29 | 25.14 | 1.40× |
| qwen4 | 248 | 64 | 8 | 24 | 1 | 1 | 49.11 | — | — |
| qwen4 | 248 | 64 | 8 | 24 | 4 | 2 | 20.43 | 21.43 | 0.95× |
| qwen4 | 248 | 64 | 8 | 24 | 8 | 2 | 14.78 | 16.20 | 0.91× |
| qwen4 | 248 | 64 | 8 | 24 | 32 | 2 | 9.33 | 11.20 | 0.83× |
| qwen4 | 509 | 64 | 8 | 24 | 1 | 1 | 49.73 | — | — |
| qwen4 | 509 | 64 | 8 | 24 | 4 | 2 | 21.14 | 21.21 | 1.00× |
| qwen4 | 509 | 64 | 8 | 24 | 8 | 2 | 14.69 | 15.71 | 0.93× |
| qwen4 | 509 | 64 | 8 | 24 | 32 | 2 | 8.95 | 10.85 | 0.82× |

All 1,324,407,808 paired scores matched bit for bit on these inputs. Group widths and rounds reuse the same positions. Ratios above one favor the wider worker pool.
