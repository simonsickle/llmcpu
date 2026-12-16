# Qwen3 4B with one draft token

[Method and decision rule](README.md) · [All comparisons](captures.json) · [Server build](../../avx512/q4-decode/two/streams/serve/build.json) · [Draft conversion](conversion.json)

A generates directly. B adds four-row singleton products. C keeps B and adds a Qwen3 0.6B draft. D also uses the split two-input product when the target verifies a proposal.

## Target verification

Within each CPU mode, every setting reproduced the direct prompt IDs, delivered IDs, text, stops and every committed score digest. The two draft settings also made the same decisions. Counts include the warm-up and reset, so each row covers 156 committed tokens. Unused target rows are excluded from the FP32 comparison.

| CPU | Log | Setting | Target calls | Accepted / offered | Unused rows | FP32 scores checked |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [AVX-512 VNNI](raw/cap231-check.json.gz) | [Log](raw/cap231-check.log.gz) | A | 156 | — | 0 | 23,702,016 |
| [AVX-512 VNNI](raw/cap231-check.json.gz) | [Log](raw/cap231-check.log.gz) | B | 156 | — | 0 | 23,702,016 |
| [AVX-512 VNNI](raw/cap231-check.json.gz) | [Log](raw/cap231-check.log.gz) | C | 92 | 64 / 82 | 18 | 23,702,016 |
| [AVX-512 VNNI](raw/cap231-check.json.gz) | [Log](raw/cap231-check.log.gz) | D | 92 | 64 / 82 | 18 | 23,702,016 |
| [AVX2](raw/cap231-avx2.json.gz) | [Log](raw/cap231-avx2.log.gz) | A | 156 | — | 0 | 23,702,016 |
| [AVX2](raw/cap231-avx2.json.gz) | [Log](raw/cap231-avx2.log.gz) | B | 156 | — | 0 | 23,702,016 |
| [AVX2](raw/cap231-avx2.json.gz) | [Log](raw/cap231-avx2.log.gz) | C | 92 | 64 / 82 | 18 | 23,702,016 |
| [AVX2](raw/cap231-avx2.json.gz) | [Log](raw/cap231-avx2.log.gz) | D | 92 | 64 / 82 | 18 | 23,702,016 |

Across CPU modes, answers matched, score digests matched and proposal decisions matched. Only within-mode equality was required.
