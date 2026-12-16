# CPU numerical checks

All 317,694,288 reference scores matched bit for bit in both optimized runs. The first uses the same worker counts as the reference. The second uses the launcher's prompt worker counts and expert scheduling.

Each run compares every float32 vocabulary score at each position. The checker verifies identical input IDs and compares SHA-256 digests for both the full stream and individual rows. The consecutive input chunks contain 1, 3, 4, 7, 8, 17, 32, 128, 256 tokens.

| Model | Positions | Vocabulary | Scores per run | Changed rows | Changed winners |
|---|---:|---:|---:|---:|---:|
| qwen4 | 456 | 248,320 | 113,233,920 | 0 | 0 |
| inkling2 | 456 | 200,058 | 91,226,448 | 0 | 0 |
| qwen38 | 456 | 248,320 | 113,233,920 | 0 | 0 |

## Tokenizer loading

All token strings, decoded pieces, attributes, scores and ranked byte-pair merges matched. Times are medians from independent vocabulary-only loads. The test alternates launch order.

| Model | Merges | Trials per build | Stock (ms) | Optimized (ms) |
|---|---:|---:|---:|---:|
| qwen4 | 247,587 | 5 | 194.0 | 137.3 |
| inkling2 | 424,413 | 5 | 198.2 | 160.0 |
| qwen38 | 247,587 | 5 | 208.7 | 141.6 |

### Direct byte decoding at startup

An [experimental loader](checks/pieces/README.md) inverted the tokenizer's byte alphabet once to decode ordinary BPE tokens directly. Unsupported symbols and special tokens kept their original decoder. The full vocabulary and merge streams matched the stock loader for all five models. The [native probes](checks/pieces/native.log) also checked every one- and two-byte input with optimized and sanitizer builds.

In [16 paired vocabulary loads per model](checks/pieces/summary.md), direct decoding won 9 times on Qwen3 0.6B, 10 on Qwen2.5 1.5B and 9 on Qwen3 4B. Median paired ratios favored direct decoding by 3–5%, but both Qwen3 results reversed with launch order. Qwen2.5 took longer in total. Granite and SmolLM2 used the same decoder in both arms and also showed timing variation. The desktop build keeps the existing parallel loader.

## Greedy token selection

The checker runs the AVX2 scan and then the full sampling chain on the same scores. It aborts if their choices differ. Ineligible selections use the full chain and do not count as verified. The timings cover selection alone. Running the scan first can warm the cache for the full chain.

| Model | Verified / generated | Median scan (µs) | Median full chain (µs) |
|---|---:|---:|---:|
| qwen4 | 96 / 96 | 33 | 278.5 |
| inkling2 | 96 / 96 | 27 | 225 |
| qwen38 | 96 / 96 | 22 | 287.5 |

These comparisons cover the listed CPU runs and input sequences. They do not establish identity across different prompt chunking, speculative decoding, GPU arithmetic or other models.
