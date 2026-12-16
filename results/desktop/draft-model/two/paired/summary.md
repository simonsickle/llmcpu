# Combining two draft inputs for Qwen3 4B

[Method and decision rule](README.md) · [All comparisons](captures.json) · [Server build](build.json) · [Draft conversion](conversion.json)

All three settings request the four-row path on AVX-512. A generates directly. B adds the 0.6B draft and split two-input products. C uses the same settings as B and combines a pending draft cache update with the next proposal.

## Target verification

Within each CPU mode, every setting reproduced the direct prompt IDs, delivered IDs, text, stops and every committed score digest. The two draft settings also made the same decisions. Counts include the warm-up and reset, so each row covers 156 committed tokens. Unused target rows are excluded from the FP32 comparison.

| CPU | Log | Setting | Target calls | Accepted / offered | Paired updates | Unused rows | FP32 scores checked |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/pair242-check.json.gz) | [Log](raw/pair242-check.log.gz) | A | 156 | — | 0 | 0 | 23,702,016 |
| [AVX-512 VNNI](raw/pair242-check.json.gz) | [Log](raw/pair242-check.log.gz) | B | 92 | 64 / 82 | 0 | 18 | 23,702,016 |
| [AVX-512 VNNI](raw/pair242-check.json.gz) | [Log](raw/pair242-check.log.gz) | C | 92 | 64 / 82 | 59 | 18 | 23,702,016 |
| [AVX2](raw/pair242-avx2.json.gz) | [Log](raw/pair242-avx2.log.gz) | A | 156 | — | 0 | 0 | 23,702,016 |
| [AVX2](raw/pair242-avx2.json.gz) | [Log](raw/pair242-avx2.log.gz) | B | 92 | 64 / 82 | 0 | 18 | 23,702,016 |
| [AVX2](raw/pair242-avx2.json.gz) | [Log](raw/pair242-avx2.log.gz) | C | 92 | 64 / 82 | 59 | 18 | 23,702,016 |

Across CPU modes, answers matched, score digests matched and proposal decisions matched. Only within-mode equality was required.
