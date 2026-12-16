# Qwen3 0.6B paired KV prefetch

[Method](README.md) · [Capture hashes](captures.json) · [Native build](../build.json)

## Score checks

Each arm used the same executable, CPU placement and layout. The checks matched the archived prompt IDs, streamed answers, cache work and every full-vocabulary FP32 digest.

| Check | CPUs | Reference | FP32 values per arm | Cached IDs per arm | Paired markers, plain / wide / hint | Prefetch markers, plain / wide / hint |
| --- | --- | --- | ---: | ---: | --- | --- |
| [3-mapped-check](raw/kvhint87-3-mapped-check.json.gz) | 0, 2, 4 | server/check-mapped | 19,447,808 | 7,424 | 0 / 1 / 1 | 0 / 0 / 1 |

These checks establish score parity. No timing result is included.
