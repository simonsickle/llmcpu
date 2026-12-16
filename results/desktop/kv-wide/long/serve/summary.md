# Qwen3 0.6B paired AVX-512 beyond 4,096 keys

[Method](README.md) · [Hashes](captures.json) · [Native build](../build.json)

[Score check](raw/long91-3-mapped-check.json.gz) matched 12,914,560 FP32 values per arm, all streamed tokens, text and cache counts. Both arms enabled paired attention and prefetch at zero-based position 4,095. Only the long arm emitted the extension marker at 4,096.

[Timing record](raw/long91-3-mapped-time.json.gz) · [Transcript](raw/long91-3-mapped-time.log.gz)

Each interval covers 16 singleton steps. Times are medians in milliseconds. Ratios divide paired time by long time, so values above one favor the extension. Each order split contains four pairs. Combined divides the two total times.

| IDs | Paired ms | Long ms | Median ratio | Wins | Paired first | Long first | Combined | Server ratio | Whole request ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,097 | 986.96 | 749.31 | 1.2795× | 8/8 | 1.3875× | 1.2594× | 1.3482× | 1.2796× | 1.2974× |
| 7,169 | 1804.46 | 1106.93 | 1.6073× | 8/8 | 1.6159× | 1.5570× | 1.6171× | 1.6074× | 1.5920× |
