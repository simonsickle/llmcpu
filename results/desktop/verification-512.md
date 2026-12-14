# Ordered verification across two KV pages

This is a single-round correctness run at prefix 509. Each 512-position continuation crosses the boundaries at 512 and 768. Some checks ran alongside low-priority compilation or a separate diagnostic process. The graph timings are indicative. Use uncached end-to-end runs to select a draft length.

A larger verification pool divides attention heads among workers while keeping the key and value boundaries and addition order of single-token decoding. Each test processes a fixed prefix and predetermined continuation tokens. We compare all FP32 vocabulary scores against sequential decoding at every continuation position.

Times include synchronized target graph evaluation and exclude model load, prompt work, drafting, sample selection and piping scores to the checker. These are costs per verified token. The [client tests](../../scripts/bench_desktop.py) include rejected guesses and time to the actual result. Each cell uses the median of per-run totals divided by continuation length. The reference length is one.

| Model | Prefix | Positions | Decode workers | Wide workers | Group | Rounds | Decode ms/token | Wide ms/token | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| inkling2 | 509 | 512 | 8 | 24 | 1 | 1 | 57.89 | — | — |
| inkling2 | 509 | 512 | 8 | 24 | 128 | 1 | 13.52 | 12.96 | 1.04× |
| inkling2 | 509 | 512 | 8 | 24 | 256 | 1 | 12.69 | 11.85 | 1.07× |
| inkling2 | 509 | 512 | 8 | 24 | 512 | 1 | 12.96 | 11.44 | 1.13× |
| qwen38 | 509 | 512 | 12 | 24 | 1 | 1 | 209.63 | — | — |
| qwen38 | 509 | 512 | 12 | 24 | 256 | 1 | 32.13 | 21.70 | 1.48× |
| qwen38 | 509 | 512 | 12 | 24 | 512 | 1 | 31.53 | 21.74 | 1.45× |
| qwen4 | 509 | 512 | 8 | 24 | 1 | 1 | 51.46 | — | — |
| qwen4 | 509 | 512 | 8 | 24 | 128 | 1 | 7.39 | 6.85 | 1.08× |
| qwen4 | 509 | 512 | 8 | 24 | 256 | 1 | 7.15 | 6.03 | 1.19× |
| qwen4 | 509 | 512 | 8 | 24 | 512 | 1 | 6.92 | 5.77 | 1.20× |

All 1,885,976,576 paired scores matched bit for bit on these inputs. Group widths and rounds reuse the same positions. Ratios above one favor the wider worker pool.
