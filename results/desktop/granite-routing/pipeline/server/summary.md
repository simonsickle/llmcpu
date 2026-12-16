# Mapped Granite CPU server measurements

[Method](README.md) · [Capture digests](captures.json) · [Verifier](pack.py)

Each worker count passed three one-slot launches of five text requests each. The default, rows-only and fused arms matched the historical mapped reference on every output ID, answer digest and complete vocabulary row digest. Each arm also matched the independent upstream checker on the fixed inputs. A separate upstream replay covered every distinct continuation after the first output.

| Workers | Fixed scores per arm | HTTP scores per arm | Upstream continuation scores | Fused Q4_K layers | Fused Q6_K layers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [2](raw/2-proof.json.gz) | 22,414,680 | 9,437,760 | 6,144,375 | 2,244 | 2,057 |
| [4](raw/4-proof.json.gz) | 22,414,680 | 9,437,760 | 6,144,375 | 2,244 | 2,057 |

## Eight process pairs per worker count

Times are medians in milliseconds. Ratios divide rows-only time by fused time in each pair. A ratio above one favors fusion. The two order columns each use four pairs. Sequence time sums five request intervals, excluding setup and work between requests. The post-first interval subtracts first-token latency in each request. Launch to end starts with server setup and includes gaps between requests.

### 2 CPU workers

[Requests and all clocks](raw/2-time.json.gz) · [Console](raw/2-time.log.gz)

| Request | Interval | Rows ms | Fused ms | Median ratio | Wins | Rows first | Fused first | Combined ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequence | Launch to end | 5122.27 | 5269.89 | 0.972× | 3/8 | 0.946× | 0.989× | 0.961× |
| sequence | Request | 4903.04 | 5085.82 | 0.962× | 3/8 | 0.947× | 0.983× | 0.968× |
| sequence | Post-first | 2810.30 | 2846.71 | 0.983× | 3/8 | 1.003× | 0.949× | 0.973× |
| cold15x32 | Setup | 152.82 | 159.63 | 1.013× | 4/8 | 0.869× | 1.064× | 0.788× |
| cold15x32 | Request | 531.71 | 561.43 | 0.941× | 3/8 | 0.911× | 0.999× | 0.947× |
| cold15x32 | First token | 133.42 | 133.23 | 0.898× | 2/8 | 0.932× | 0.894× | 0.919× |
| cold15x32 | Post-first | 399.75 | 426.97 | 0.978× | 2/8 | 0.927× | 0.987× | 0.955× |
| cold15x32 | p95 gap | 15.05 | 17.11 | 0.980× | 2/8 | 0.980× | 0.895× | 0.966× |
| 15x32 | Request | 466.51 | 474.32 | 1.033× | 5/8 | 0.974× | 1.033× | 0.988× |
| 15x32 | First token | 80.09 | 106.48 | 0.826× | 1/8 | 0.841× | 0.787× | 0.807× |
| 15x32 | Post-first | 387.45 | 351.11 | 1.121× | 5/8 | 1.069× | 1.121× | 1.037× |
| 15x32 | p95 gap | 18.18 | 14.64 | 1.486× | 5/8 | 1.125× | 1.586× | 1.268× |
| 15x64 | Request | 912.83 | 960.62 | 0.970× | 3/8 | 1.105× | 0.892× | 0.996× |
| 15x64 | First token | 83.79 | 96.65 | 0.937× | 3/8 | 0.996× | 0.831× | 0.913× |
| 15x64 | Post-first | 819.31 | 854.34 | 0.989× | 3/8 | 1.114× | 0.893× | 1.006× |
| 15x64 | p95 gap | 16.09 | 16.28 | 1.098× | 5/8 | 1.252× | 0.770× | 1.066× |
| 128x32 | Request | 765.44 | 921.09 | 0.897× | 3/8 | 0.830× | 1.035× | 0.898× |
| 128x32 | First token | 341.60 | 396.66 | 0.965× | 2/8 | 0.840× | 1.006× | 0.866× |
| 128x32 | Post-first | 437.38 | 493.97 | 0.910× | 2/8 | 0.855× | 1.040× | 0.925× |
| 128x32 | p95 gap | 16.86 | 17.32 | 1.006× | 5/8 | 0.764× | 1.114× | 0.919× |
| 509x32 | Request | 2176.43 | 2195.19 | 0.997× | 4/8 | 0.997× | 0.991× | 0.985× |
| 509x32 | First token | 1409.45 | 1441.29 | 1.017× | 5/8 | 0.980× | 1.038× | 1.007× |
| 509x32 | Post-first | 720.51 | 728.02 | 1.010× | 4/8 | 1.023× | 0.915× | 0.946× |
| 509x32 | p95 gap | 29.52 | 29.68 | 1.005× | 4/8 | 1.036× | 0.816× | 0.834× |
