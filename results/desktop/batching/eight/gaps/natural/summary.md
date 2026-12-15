# Short chat queues

Each model answers the same 32 independent questions on one server per arm. The controls use one slot and the original eight-slot scheduler. The experimental eight-slot scheduler groups separated active slots. Each answer matched the one-slot token IDs, stop type, text digest and complete FP32 logit row digests.

## Score runs

FP32 counts include 16 isolated probes. The other counts cover only the queue. Graph counts measure how often the server ran the model. Timings require separate trials.

| Model | Prompt IDs | Output IDs | EOS | FP32 values per arm | Solo calls | Default calls | Gaps calls | Gap graphs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [granite-moe](raw/gapchat62-granite-scores.json.gz) | 687 | 309 | 14 | 18,334,815 | 309 | 114 | 83 | 29 |
| [qwen3-0.6b](raw/gapchat62-q3-scores.json.gz) | 764 | 336 | 14 | 58,343,424 | 336 | 131 | 85 | 31 |

[Method and limitations](README.md) · [All questions](check.py) · [Capture index](captures.json)
