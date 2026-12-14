# Loading two Q4_K scale records together

Each layout has a warm server. They share the original memory-mapped files and use the same worker placement. Only one runs a request at a time. Every round uses the same text, fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout runs first, second and so on equally often. Within a cycle every layout follows each other layout equally often.

The [new assembly](../../src/desktop/kquants.S) starts a 32-byte load four bytes before each pair of 12-byte records. Two byte shuffles align the two scale fields and paired nibbles within separate 128-bit lanes. The final shuffles duplicate each scale and pair both minima in the order of the integer dot products. The [test](../../tests/records.inc) tries all 256 values of all 96 header bytes. The GGUFs and RAM layout are unchanged. Base is the build before [17237c1](https://github.com/simonsickle/llmcpu/commit/17237c1). Test includes that commit. Both use the same launcher options. The individual trial files include SHA-256 hashes of both executables.

Timing columns are medians. The gap columns are the median and 95th percentile of client token intervals within a request. Savings are the median of paired reductions in total time relative to the first configuration in the same round. Wins count strictly faster finishes. The trial range shows how much total time varied. Small differences may be noise.

## inkling2

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 32 | base | 424.3 | 424.3 | 50.7 | 60.9 | 19.06 | 2.056 | 2.007–2.199 | — | — |
| 32 → 32 | test | 434.9 | 434.9 | 50.7 | 57.5 | 18.98 | 2.058 | 2.008–2.151 | +0.35% | 3/6 |
| 256 → 32 | base | 1767.6 | 1767.6 | 52.9 | 64.1 | 18.33 | 3.451 | 3.416–3.669 | — | — |
| 256 → 32 | test | 1765.5 | 1765.5 | 52.8 | 60.8 | 18.43 | 3.449 | 3.423–3.548 | -0.20% | 3/6 |

## qwen38

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 32 | base | 716.4 | 716.4 | 202.3 | 216.9 | 4.91 | 7.027 | 6.925–7.142 | — | — |
| 32 → 32 | test | 630.6 | 630.6 | 202.4 | 216.0 | 4.91 | 6.952 | 6.889–7.459 | +0.78% | 4/6 |
| 256 → 32 | base | 3760.6 | 3760.6 | 203.1 | 216.2 | 4.90 | 10.091 | 10.057–10.242 | — | — |
| 256 → 32 | test | 3773.8 | 3773.8 | 202.9 | 217.6 | 4.90 | 10.103 | 10.062–10.718 | -0.17% | 3/6 |

## qwen4

All 6 rounds per case produced identical token IDs across layouts. Launch, file preparation and warm-up are excluded.

| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 → 32 | base | 251.4 | 251.4 | 45.0 | 50.4 | 21.82 | 1.678 | 1.635–1.824 | — | — |
| 32 → 32 | test | 252.7 | 252.7 | 44.9 | 50.6 | 21.84 | 1.672 | 1.650–1.756 | +1.30% | 4/6 |
| 256 → 32 | base | 1173.8 | 1173.8 | 45.5 | 51.3 | 21.49 | 2.617 | 2.588–2.748 | — | — |
| 256 → 32 | test | 1165.9 | 1165.9 | 46.3 | 54.8 | 20.40 | 2.692 | 2.592–2.796 | -3.23% | 2/6 |

## Interpretation

All 36 pairs matched. No model showed a consistent improvement for both prompt lengths. Qwen4 finished 1.30% faster on the short prompt but 3.23% slower at 256 input tokens by median within-pair change. On Qwen3.8 median paired decode rates differed by less than 0.1% for each prompt size. The inner loop speedup did not translate into the same improvement in application time. A [12-pair follow-up](layouts-fields-long.md) kept the 256-token Qwen4 input and extended the output to 128 tokens. Median time was 7.168 s before and 7.122 s after. The new kernel won seven pairs with a 0.63% median paired reduction. Its decode rate moved from 21.44 to 21.46 tokens/s. The apparent slowdown did not repeat, but the differences are too small to establish a useful application speedup.

The [individual trials](kernel-fields/) include the executable hashes. Reproduce the comparison with `scripts/bench_layouts.py qwen4 inkling2 qwen38 --baseline PATH_TO_EARLIER_SERVER --inputs 32 256 --outputs 32 --rounds 6`.
