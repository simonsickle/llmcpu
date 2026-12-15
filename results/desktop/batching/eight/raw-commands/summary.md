# Raw queue parity

Each model used one, four and eight slots. Within each model all three commands returned the same JSON Lines, including IDs, text, stops and lengths.

| Model | Requests per launch | Repeats | Prompt tokens | Generated tokens | Limit | EOS | Word | Output bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen3-0.6b | 24 | 11 | 946 | 153 | 24 | 0 | 0 | 2762 |
| granite-moe | 24 | 11 | 1111 | 153 | 24 | 0 | 0 | 2819 |

## SHA-256 of the exact streams

- Standard input, 2876 bytes, 24 requests, `b5fcad1ae68ea1042cb67ff16663c57749644fb5f2c109a5cc43dbaf6d80492b`
- qwen3-0.6b standard output, `33ed67d52d6192a9bb499941b6111e6df4e0e8d61fedb5496bb23b7328e4803d`
- granite-moe standard output, `663589606a9289687f25685b87f0a5adc888adb7aa46ff76383f6f55b373a48a`

[Method and replay instructions](README.md)
