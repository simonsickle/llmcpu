# Attention with a fixed reduction order

A larger verification pool divides attention heads among workers while keeping the key and value boundaries and addition order of single-token decoding. Each test processes a fixed prefix and predetermined continuation tokens. We compare all FP32 vocabulary scores against sequential decoding at every continuation position.

Times include synchronized target graph evaluation and exclude model load, prompt work, drafting, sample selection and piping scores to the checker. These are costs per verified token. The [client tests](../../scripts/bench_desktop.py) include rejected guesses and time to the actual result. Each cell uses the median of per-run totals divided by continuation length. The reference length is one.

For each worker count, shared reduction splits one query across the pool. Private reduction assigns every chunk of a query head to one worker. It uses the same arithmetic and needs one queue barrier per operation. Both timings include the entire graph. The sequential reference appears only once.

| Model | Prefix | Positions | Group | Workers | KV splits | Rounds | Shared ms/token | Private ms/token | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inkling2 | 509 | 256 | 1 | 8 | 8 | 1 | 56.77 | — | — |
| inkling2 | 509 | 256 | 64 | 8 | 8 | 1 | 14.68 | 13.54 | 1.08× |
| inkling2 | 509 | 256 | 64 | 24 | 8 | 1 | 13.98 | 12.11 | 1.15× |
| inkling2 | 509 | 256 | 256 | 8 | 8 | 1 | 12.17 | 11.03 | 1.10× |
| inkling2 | 509 | 256 | 256 | 24 | 8 | 1 | 11.39 | 8.86 | 1.29× |
| qwen38 | 509 | 256 | 1 | 12 | 12 | 1 | 204.60 | — | — |
| qwen38 | 509 | 256 | 64 | 12 | 12 | 1 | 33.84 | 31.63 | 1.07× |
| qwen38 | 509 | 256 | 64 | 24 | 12 | 1 | 22.84 | 22.14 | 1.03× |
| qwen38 | 509 | 256 | 256 | 12 | 12 | 1 | 31.55 | 29.83 | 1.06× |
| qwen38 | 509 | 256 | 256 | 24 | 12 | 1 | 20.97 | 20.15 | 1.04× |

All 918,278,144 paired scores matched bit for bit on these inputs. Group widths and rounds reuse the same positions. Ratios above one favor private reduction.
