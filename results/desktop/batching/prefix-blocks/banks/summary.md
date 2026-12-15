# Live prefix banks on three CPU workers

Only the [checks](README.md) with original captures below are included. Each queue reads and finishes one request at a time. The adjacent policy keeps the last prompt. Banks keeps up to three prompts in separate KV streams. All policies share the same CPU model and worker settings within each comparison.

## Correctness and memory

Both cached policies matched fresh prefill on all input IDs, output IDs, response digests and full FP32 row digests in every listed score check. Each memory reading is the process peak for the indicated arm of that score check. The prompt and score timers are excluded.

| Model | Check | Output IDs | FP32 values per arm | Cached, adjacent | Cached, banks | Computed, adjacent | Computed, banks | Peak MiB, adjacent | Peak MiB, banks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | [smoke](raw/cross54-smoke-q3.json.gz) | 12 | 1,823,232 | 0 | 256 | 1,034 | 778 | 909.3 | 1357.2 |
| granite-moe | [smoke](raw/cross54-smoke-granite.json.gz) | 12 | 589,860 | 0 | 256 | 1,034 | 778 | 926.9 | 1119.4 |

## Four paired launches per policy

No timing record is included.
