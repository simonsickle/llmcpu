# Attention with a fixed reduction order

A larger verification pool divides attention heads among workers while keeping the key and value boundaries and addition order of single-token decoding. Each test processes a fixed prefix and predetermined continuation tokens. We compare all FP32 vocabulary scores against sequential decoding at every continuation position.

Times include synchronized target graph evaluation and exclude model load, prompt work, drafting, sample selection and piping scores to the checker. These are costs per verified token. The [client tests](../../scripts/bench_desktop.py) include rejected guesses and time to the actual result. Each cell uses the median of per-run totals divided by continuation length. The reference length is one.

For each worker count, shared reduction splits one query across the pool. Private reduction assigns every chunk of a query head to one worker. It uses the same arithmetic and needs one queue barrier per operation. Both timings include the entire graph. The sequential reference appears only once.

| Model | Prefix | Positions | Group | Workers | KV splits | Rounds | Shared ms/token | Private ms/token | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inkling2 | 248 | 64 | 1 | 8 | 8 | 1 | 58.21 | — | — |
| inkling2 | 248 | 64 | 4 | 8 | 8 | 2 | 31.07 | 30.94 | 1.00× |
| inkling2 | 248 | 64 | 4 | 24 | 8 | 2 | 30.03 | 28.92 | 1.04× |
| inkling2 | 248 | 64 | 8 | 8 | 8 | 2 | 24.30 | 23.27 | 1.04× |
| inkling2 | 248 | 64 | 8 | 24 | 8 | 2 | 23.32 | 21.63 | 1.08× |
| inkling2 | 248 | 64 | 32 | 8 | 8 | 2 | 15.54 | 14.59 | 1.07× |
| inkling2 | 248 | 64 | 32 | 24 | 8 | 2 | 14.42 | 12.24 | 1.18× |
| inkling2 | 509 | 64 | 1 | 8 | 8 | 1 | 58.93 | — | — |
| inkling2 | 509 | 64 | 4 | 8 | 8 | 2 | 31.98 | 31.23 | 1.02× |
| inkling2 | 509 | 64 | 4 | 24 | 8 | 2 | 31.44 | 29.44 | 1.07× |
| inkling2 | 509 | 64 | 8 | 8 | 8 | 2 | 24.89 | 24.42 | 1.02× |
| inkling2 | 509 | 64 | 8 | 24 | 8 | 2 | 24.17 | 22.31 | 1.08× |
| inkling2 | 509 | 64 | 32 | 8 | 8 | 2 | 17.01 | 15.59 | 1.09× |
| inkling2 | 509 | 64 | 32 | 24 | 8 | 2 | 15.83 | 14.68 | 1.08× |
| qwen38 | 248 | 64 | 1 | 12 | 12 | 1 | 205.96 | — | — |
| qwen38 | 248 | 64 | 4 | 12 | 12 | 2 | 61.90 | 59.73 | 1.04× |
| qwen38 | 248 | 64 | 4 | 24 | 12 | 2 | 56.35 | 56.02 | 1.01× |
| qwen38 | 248 | 64 | 8 | 12 | 12 | 2 | 43.69 | 42.23 | 1.03× |
| qwen38 | 248 | 64 | 8 | 24 | 12 | 2 | 36.26 | 35.87 | 1.01× |
| qwen38 | 248 | 64 | 32 | 12 | 12 | 2 | 34.31 | 33.28 | 1.03× |
| qwen38 | 248 | 64 | 32 | 24 | 12 | 2 | 25.44 | 24.48 | 1.04× |
| qwen38 | 509 | 64 | 1 | 12 | 12 | 1 | 205.37 | — | — |
| qwen38 | 509 | 64 | 4 | 12 | 12 | 2 | 62.92 | 61.11 | 1.03× |
| qwen38 | 509 | 64 | 4 | 24 | 12 | 2 | 57.12 | 56.41 | 1.01× |
| qwen38 | 509 | 64 | 8 | 12 | 12 | 2 | 45.48 | 42.77 | 1.06× |
| qwen38 | 509 | 64 | 8 | 24 | 12 | 2 | 36.82 | 35.81 | 1.03× |
| qwen38 | 509 | 64 | 32 | 12 | 12 | 2 | 35.28 | 33.97 | 1.04× |
| qwen38 | 509 | 64 | 32 | 24 | 12 | 2 | 25.53 | 25.28 | 1.01× |

All 1,377,417,216 paired scores matched bit for bit on these inputs. Group widths and rounds reuse the same positions. Ratios above one favor private reduction.
