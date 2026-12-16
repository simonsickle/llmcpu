# Eight-slot command checks after correcting the verifier

[Reproduction](README.md) · [Change and rejected attempts](correction.json) · [New evidence](captures.jsonl)

Each new run uses the same CPU model, launcher, binary, input and three inference workers as its control.
CLI counts include the single-slot, four-slot and eight-slot candidate commands. The old binary
provides the one-slot reference. Every width lists observed graph counts on the eight-slot server.
The counts include single-row prompts. Configuring eight slots does not guarantee eight simultaneous
decode rows. The two original rejections are excluded.

| Model | CPU dispatch | Replies | IDs | FP32 per arm | CLI | HTTP threads for 1 / 4 / 8 | Rows × calls | Output SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| [qwen3-0.6b](raw/bundle85-q3-queue-1.json.gz) | Automatic | 11 | 100 | 15,193,600 | 3 | 2 / 8 / 8 | 1 × 22, 2 × 4, 3 × 2, 4 × 1, 6 × 2, 8 × 6 | [932ae48af237](raw/bundle85-q3-queue-1.log) |
| [granite-moe](raw/bundle85-granite-queue-1.json.gz) | Automatic | 11 | 99 | 4,866,345 | 3 | 2 / 8 / 8 | 1 × 20, 2 × 6, 3 × 1, 4 × 2, 8 × 7 | [657decc53cb0](raw/bundle85-granite-queue-1.log) |
| [qwen3-0.6b](raw/bundle85-q3-queue-1-avx2.json.gz) | AVX2 restriction | 11 | 100 | 15,193,600 | 3 | 2 / 8 / 8 | 1 × 22, 2 × 5, 3 × 2, 6 × 1, 8 × 7 | [932ae48af237](raw/bundle85-q3-queue-1-avx2.log) |
| [granite-moe](raw/bundle85-granite-queue-1-avx2.json.gz) | AVX2 restriction | 11 | 99 | 4,866,345 | 3 | 2 / 8 / 8 | 1 × 20, 2 × 6, 3 × 1, 4 × 2, 8 × 7 | [657decc53cb0](raw/bundle85-granite-queue-1-avx2.log) |
