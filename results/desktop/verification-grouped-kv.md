# Verifying several proposed tokens together

The direct reference uses individual attention heads. Verification shares each FP16 key and value across two or three FP32 query heads. Eligible multi-token runs use the larger worker pool and private reduction with the reference partition boundaries.

Each comparison feeds the target the same prompt followed by 64 predetermined input tokens. The single-token reference and each verification width see the same history, even after a mismatch. The checker compares the SHA-256 of every complete FP32 vocabulary vector and its top token. The prefix length counts the prompt only. Indices in the raw files start at zero.

Ordinary verification can sum floating-point values in a different order. The ordered mode shares weight loads while matching the decoding order for small matrix products and attention. Both use the full target. This test covers the listed histories and batch sizes. It cannot prove that every possible generation will be identical.

| Model | Prefix | Group width | Order | Scores compared | Changed vectors | Changed top IDs |
|---|---:|---:|---|---:|---:|---:|
| inkling2 | 248 | 4 | ordered | 12,803,712 | 0 | 0 |
| inkling2 | 248 | 16 | ordered | 12,803,712 | 0 | 0 |
| inkling2 | 248 | 64 | ordered | 12,803,712 | 0 | 0 |
| inkling2 | 509 | 4 | ordered | 12,803,712 | 0 | 0 |
| inkling2 | 509 | 16 | ordered | 12,803,712 | 0 | 0 |
| inkling2 | 509 | 64 | ordered | 12,803,712 | 0 | 0 |
| qwen38 | 248 | 4 | ordered | 15,892,480 | 0 | 0 |
| qwen38 | 248 | 16 | ordered | 15,892,480 | 0 | 0 |
| qwen38 | 248 | 64 | ordered | 15,892,480 | 0 | 0 |
| qwen38 | 509 | 4 | ordered | 15,892,480 | 0 | 0 |
| qwen38 | 509 | 16 | ordered | 15,892,480 | 0 | 0 |
| qwen38 | 509 | 64 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 4 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 16 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 64 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 4 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 16 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 64 | ordered | 15,892,480 | 0 | 0 |
