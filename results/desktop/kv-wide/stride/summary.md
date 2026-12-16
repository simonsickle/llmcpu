# AVX-512 cache row order on synthetic Qwen3 shapes

[Method](README.md) · [Intervals](raw/time.log) · [Every paired ratio](summary.json)

Each interval covers eight synthetic layers. One CPU runs the three worker chunks in sequence. The times are median milliseconds per layer. Each ratio divides the first time by the second within one rotation. The last two columns split the median by which arm ran earlier. A win means a shorter interval for the second arm.

## Elapsed time

| Visible | First | Second | First ms | Second ms | Paired | Wins | MAD | First earlier | Second earlier |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,049 | Original | Heads | 1.2085 | 1.1891 | 1.0180× | 11/12 | 0.0119 | 1.0167× | 1.0205× |
| 2,049 | Original | Blocks | 1.2085 | 1.1521 | 1.0501× | 11/12 | 0.0162 | 1.0638× | 1.0361× |
| 2,049 | Heads | Blocks | 1.1891 | 1.1521 | 1.0265× | 9/12 | 0.0153 | 1.0335× | 1.0161× |
| 3,585 | Original | Heads | 2.2656 | 2.2085 | 1.0207× | 7/12 | 0.0418 | 1.0207× | 1.0174× |
| 3,585 | Original | Blocks | 2.2656 | 2.1262 | 1.0462× | 10/12 | 0.0165 | 1.0451× | 1.0462× |
| 3,585 | Heads | Blocks | 2.2085 | 2.1262 | 1.0374× | 9/12 | 0.0298 | 1.0540× | 1.0182× |

## Thread CPU time

| Visible | First | Second | First ms | Second ms | Paired | Wins | MAD | First earlier | Second earlier |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,049 | Original | Heads | 1.2088 | 1.1896 | 1.0180× | 11/12 | 0.0120 | 1.0167× | 1.0204× |
| 2,049 | Original | Blocks | 1.2088 | 1.1525 | 1.0502× | 11/12 | 0.0162 | 1.0639× | 1.0361× |
| 2,049 | Heads | Blocks | 1.1896 | 1.1525 | 1.0265× | 9/12 | 0.0153 | 1.0334× | 1.0161× |
| 3,585 | Original | Heads | 2.2660 | 2.2090 | 1.0211× | 7/12 | 0.0414 | 1.0211× | 1.0174× |
| 3,585 | Original | Blocks | 2.2660 | 2.1266 | 1.0462× | 10/12 | 0.0166 | 1.0451× | 1.0462× |
| 3,585 | Heads | Blocks | 2.2090 | 2.1266 | 1.0371× | 9/12 | 0.0298 | 1.0540× | 1.0178× |

The guard compared 74,880 FP32 values per policy across 36 chunks. The timing run checked all partials after every interval. These measurements exclude other model operations and give no token rate.
