# Resident HTTP timings for Qwen3 0.6B

Each profile uses four pairs. The server starts afresh for each arm, then answers eight pretokenized questions in sequence. The sequence clock starts just before the first completion request. It includes uncached work, generation, local HTTP and JSON. It excludes server startup, model and code checks, tokenization and teardown.

The blocks and partial columns are separate medians in seconds. The speedup is the median of within-pair time ratios, blocks over partial. MAD is the median absolute deviation of those ratios. Both order columns summarize two pairs each. The sample is too small for general latency estimates.

## chat · AVX-512 VNNI

[Scores](../raw/qpartial66-chat.json.gz) · [Timing JSON](qpartial66-time-chat.json.gz) · [Console](qpartial66-time-chat.log)

| Clock | Blocks | Partial | Speedup | MAD | Wins | Blocks first | Partial first |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sequence | 8.941 | 6.656 | 1.392× | 0.061 | 4/4 | 1.442× | 1.346× |
| Server prompt time | 8.116 | 5.802 | 1.447× | 0.059 | 4/4 | 1.498× | 1.401× |
| Server generation time | 0.861 | 0.823 | 1.006× | 0.064 | 2/4 | 1.065× | 0.979× |
| First complete response | 0.779 | 0.998 | 0.845× | 0.125 | 1/4 | 0.995× | 0.720× |
| Second complete response | 1.524 | 1.418 | 1.107× | 0.097 | 3/4 | 1.270× | 1.010× |
| Mean response arrival | 4.687 | 3.764 | 1.269× | 0.054 | 4/4 | 1.357× | 1.231× |
| Setup | 0.272 | 0.259 | 1.074× | 0.207 | 2/4 | 0.867× | 1.345× |
| Setup + sequence | 9.256 | 6.892 | 1.378× | 0.056 | 4/4 | 1.419× | 1.345× |

Sequence ratios in launch order were 1.376×, 1.407×, 1.285×, 1.508×.

## fields · AVX-512 VNNI

[Scores](../raw/qpartial66-fields.json.gz) · [Timing JSON](qpartial66-time-fields.json.gz) · [Console](qpartial66-time-fields.log)

| Clock | Blocks | Partial | Speedup | MAD | Wins | Blocks first | Partial first |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sequence | 6.226 | 5.701 | 1.102× | 0.019 | 4/4 | 1.105× | 1.089× |
| Server prompt time | 5.412 | 4.855 | 1.118× | 0.023 | 4/4 | 1.118× | 1.117× |
| Server generation time | 0.751 | 0.792 | 0.992× | 0.039 | 2/4 | 1.030× | 0.919× |
| First complete response | 1.228 | 1.230 | 1.001× | 0.029 | 2/4 | 0.927× | 1.001× |
| Second complete response | 1.751 | 1.716 | 1.030× | 0.098 | 2/4 | 1.008× | 1.030× |
| Mean response arrival | 3.689 | 3.438 | 1.070× | 0.051 | 4/4 | 1.066× | 1.070× |
| Setup | 0.305 | 0.267 | 0.929× | 0.208 | 1/4 | 1.514× | 0.929× |
| Setup + sequence | 6.670 | 5.967 | 1.082× | 0.031 | 4/4 | 1.112× | 1.082× |

Sequence ratios in launch order were 1.086×, 1.061×, 1.118×, 1.124×.

## raw · AVX-512 VNNI

[Scores](../raw/qpartial66-raw.json.gz) · [Timing JSON](qpartial66-time-raw.json.gz) · [Console](qpartial66-time-raw.log)

| Clock | Blocks | Partial | Speedup | MAD | Wins | Blocks first | Partial first |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sequence | 10.136 | 6.609 | 1.486× | 0.067 | 4/4 | 1.449× | 1.527× |
| Server prompt time | 8.518 | 5.186 | 1.595× | 0.054 | 4/4 | 1.563× | 1.697× |
| Server generation time | 1.571 | 1.519 | 1.000× | 0.042 | 2/4 | 1.043× | 1.000× |
| First complete response | 0.794 | 0.843 | 0.912× | 0.067 | 1/4 | 0.863× | 0.987× |
| Second complete response | 1.669 | 1.255 | 1.319× | 0.080 | 4/4 | 1.227× | 1.398× |
| Mean response arrival | 5.152 | 3.579 | 1.449× | 0.043 | 4/4 | 1.388× | 1.449× |
| Setup | 0.267 | 0.382 | 0.699× | 0.090 | 1/4 | 0.999× | 0.631× |
| Setup + sequence | 10.438 | 6.942 | 1.462× | 0.059 | 4/4 | 1.428× | 1.474× |

Sequence ratios in launch order were 1.382×, 1.456×, 1.598×, 1.516×.
