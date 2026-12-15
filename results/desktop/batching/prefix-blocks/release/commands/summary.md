# Reusing a directory in a CPU prompt queue

Each command starts a new Python process and a new CPU server with mapped weights. Both modes use one 2,048-token slot, 256-token microbatches and three workers on CPUs 0, 2 and 4. Recompute processes every prompt from scratch. Reuse keeps only whole blocks shared with the immediately preceding prompt and leaves each prompt’s final token out of the cache.

All commands in a comparison emitted byte-identical JSON Lines in input order. The CLI validates the server’s cached and processed counts against the tokenized input on each request. The archive records full prompt lengths, answer strings, stop reasons and output lengths. It does not contain token IDs, cache counts, logits or per-kernel traces. It cannot verify factual accuracy or a particular instruction set.

## Untimed chat checks

Each smoke test ran two commands with the first two directory questions, a short unrelated question, then the first directory question again. The repeated answer, stop and counts matched even after the unrelated prompt. Each smoke run is separate from the timing trials.

## Work per command

Greedy generation stopped naturally or at the eight-token cap. The input totals include every prompt token, including any reused prefix. Each row describes one command, independent of the launch count.

| Model | Input | Launches | Input tokens | Output tokens | EOS | Stop word | Limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| granite-moe | smoke | 2 | 3,612 | 22 | 2 | 0 | 2 |
| qwen3-0.6b | smoke | 2 | 3,327 | 25 | 3 | 0 | 1 |

## Record checksums

The `reuse51` launcher used server SHA-256 `4036aa5673063e219f3009078734743bbe1311316bf909912eb20150900e815b`.

* granite-moe smoke report SHA-256 is `983a8f106ffa09b0c669124e2b33dde249f88e2b5cb802c64d64e3c5a91b59ca`.
* qwen3-0.6b smoke report SHA-256 is `f74539df6ae0c2cff33622ddb752c6e32939baa210acaa5718d4a2f73c10633a`.
