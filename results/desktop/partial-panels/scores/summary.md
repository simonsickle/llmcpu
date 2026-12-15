# Unwrapped CPU score comparisons

[Protocol](README.md) · [Staged patch](../release.patch.gz) · [File hashes](SHA256SUMS) · [Capture driver](scores.py)

Every recorded input ID, winning ID and FP32 score matched the upstream checker byte for byte. Each case used four fresh processes with identical token IDs and mapped weights. The three comparisons cover the previous release, padding disabled and padding enabled.

| Receipt | Mode | Cases | Padded cases | Positions per arm | FP32 values per arm | Console |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [qwen3-0.6b · pilot](raw/pad59-check-pilot-q8.json) | 1 | 2 | 2 | 59 | 8,964,224 | [log](raw/pad59-check-pilot-q8.log) |
| [qwen2.5-1.5b-q4-0 · pilot](raw/pad59-check-pilot-q4.json) | 3 (both) | 2 | 2 | 59 | 8,964,224 | [log](raw/pad59-check-pilot-q4.log) |
| [qwen2.5-1.5b-q4-0 · pilot](raw/pad59-check-pilot-q4-1.json) | 1 (ordinary) | 2 | 2 | 59 | 8,964,224 | [log](raw/pad59-check-pilot-q4-1.log) |
| [qwen2.5-1.5b-q4-0 · pilot](raw/pad59-check-pilot-q4-2.json) | 2 (split) | 2 | 2 | 59 | 8,964,224 | [log](raw/pad59-check-pilot-q4-2.log) |
| [qwen3-0.6b · expanded](raw/pad59-check-expanded-q8.json) | 1 | 24 | 8 | 536 | 81,437,696 | [log](raw/pad59-check-expanded-q8.log) |
| [qwen2.5-1.5b-q4-0 · expanded](raw/pad59-check-expanded-q4.json) | 3 (both) | 24 | 8 | 536 | 81,437,696 | [log](raw/pad59-check-expanded-q4.log) |

The archive contains 48 distinct combinations of model, graph and input width. Modes and suites can repeat the same cases. Each position has 151,936 scores. A padded case requires the selected marker in the enabled process and its absence in the three other processes. These records check exactness and branch entry. They contain no throughput or latency measurements.
