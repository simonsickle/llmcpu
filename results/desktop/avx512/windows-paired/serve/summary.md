# Qwen3 0.6B long-context checks on Linux

[Method](README.md) · [Original Linux scores](../../../kv-wide/long/serve/summary.md)

Each row matched the original tokens, text, cache work, process status and FP32 score digests. Counts are per arm. Exit codes list paired first and extended second.

| Linux caller | Server SHA-256 prefix | Requests | Vectors | FP32 values | Exits | Transcript | JSON SHA-256 |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| [Linux with Windows x64 functions](raw/windows94-external-check.json.gz) | [389d94f735e7](../build.json) | 5 | 85 | 12,914,560 | 0 / 0 | [Log](raw/windows94-external-check.log.gz) | `09d45ccd1f54162cefd012685f618d9f6bda813f052461b120dc8f89205dc545` |
| [Linux with GCC functions](raw/windows94-normal-check.json.gz) | [e6a70e201857](../build.json) | 5 | 85 | 12,914,560 | 0 / 0 | [Log](raw/windows94-normal-check.log.gz) | `eeeac959f4b944118df4b4b984ae18c7f55d4613641e171fdeb71b4dfd84f400` |
