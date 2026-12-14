# Attention with a fixed reduction order

A larger verification pool divides attention heads among workers while keeping the key and value boundaries and addition order of single-token decoding. Each test processes a fixed prefix and predetermined continuation tokens. We compare all FP32 vocabulary scores against sequential decoding at every continuation position.

Times include synchronized target graph evaluation and exclude model load, prompt work, drafting, sample selection and piping scores to the checker. These are costs per verified token. The [client tests](../../scripts/bench_desktop.py) include rejected guesses and time to the actual result. Each cell uses the median of per-run totals divided by continuation length. The reference length is one.

| Model | Prefix | Positions | Decode workers | Wide workers | Group | Rounds | Decode ms/token | Wide ms/token | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inkling2 | 509 | 256 | 8 | 24 | 1 | 1 | 56.65 | — | — |
| inkling2 | 509 | 256 | 8 | 24 | 64 | 1 | 14.89 | 13.74 | 1.08× |
| inkling2 | 509 | 256 | 8 | 24 | 128 | 1 | 12.62 | 11.85 | 1.07× |
| inkling2 | 509 | 256 | 8 | 24 | 256 | 1 | 12.20 | 11.37 | 1.07× |
| qwen38 | 509 | 256 | 12 | 24 | 1 | 1 | 206.33 | — | — |
| qwen38 | 509 | 256 | 12 | 24 | 64 | 1 | 33.31 | 22.87 | 1.46× |
| qwen38 | 509 | 256 | 12 | 24 | 128 | 1 | 32.44 | 21.52 | 1.51× |
| qwen38 | 509 | 256 | 12 | 24 | 256 | 1 | 31.79 | 21.22 | 1.50× |
| qwen4 | 509 | 256 | 8 | 24 | 1 | 1 | 49.40 | — | — |
| qwen4 | 509 | 256 | 8 | 24 | 64 | 1 | 8.11 | 8.29 | 0.98× |
| qwen4 | 509 | 256 | 8 | 24 | 128 | 1 | 7.16 | 6.79 | 1.05× |
| qwen4 | 509 | 256 | 8 | 24 | 256 | 1 | 7.08 | 5.99 | 1.18× |

All 1,070,128,128 paired scores matched bit for bit on these inputs. Group widths and rounds reuse the same positions. Ratios above one favor the wider worker pool.
