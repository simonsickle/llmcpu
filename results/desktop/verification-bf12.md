# Verifying several proposed tokens together

The verifier looks up the high byte of each BF16 weight and reuses the reconstructed value across two or three columns. The one-token path reads the original GGUF without a sidecar.

Each comparison feeds the target the same prompt followed by 64 predetermined input tokens. The single-token reference and each verification width see the same history, even after a mismatch. The checker compares the SHA-256 of every complete FP32 vocabulary vector and its top token. The prefix length counts the prompt only. Indices in the raw files start at zero.

Ordinary verification can sum floating-point values in a different order. The ordered mode shares weight loads while matching the decoding order for small matrix products and attention. Both use the full target. This test covers the listed histories and batch sizes. It cannot prove that every possible generation will be identical.

| Model | Prefix | Group width | Order | Scores compared | Changed vectors | Changed top IDs |
|---|---:|---:|---|---:|---:|---:|
| qwen4 | 1 | 2 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 1 | 3 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 1 | 4 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 1 | 5 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 1 | 7 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 1 | 8 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 1 | 16 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 2 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 3 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 4 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 5 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 7 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 8 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 248 | 16 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 2 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 3 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 4 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 5 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 7 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 8 | ordered | 15,892,480 | 0 | 0 |
| qwen4 | 509 | 16 | ordered | 15,892,480 | 0 | 0 |
