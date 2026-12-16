# AVX-512 MXFP4 panel checks

[Protocol](README.md) · [Native build](build.json) · [Native logs](native.json.gz) · [Sweep records](captures.json)

Both assembly paths reproduced the GGML row dot in 224 guarded cases. There were **52,416 FP32 comparisons** across the two paths, with 26,208 per path. Six software controls kept the compact kernel off. Zig assembled a Windows x64 object. Runtime checks used Linux only.

The columns in microseconds give median time per strip on one logical CPU. Ratios divide original time by compact time within each pair. Higher than one favors compact. The two order columns split the pairs by which arm went first. Each sweep uses synthetic data and includes activation preparation. These figures do not measure full-model speed.

## Quick

[Original JSON Lines and console](raw/quick.json.gz)

| K | Rows | Inputs | Banks | Input stride in vectors | Original µs | Compact µs | Ratio | MAD | Original first | Compact first | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2880 | 128 | 5 | 1 | 1 | 30.268 | 31.971 | 0.9588 | 0.0402 | 0.9717 | 0.9535 | 3/12 |
| 2880 | 128 | 5 | 16 | 4 | 30.164 | 32.471 | 0.9372 | 0.0194 | 0.9325 | 0.9401 | 0/12 |
| 2880 | 128 | 6 | 1 | 1 | 33.130 | 35.311 | 0.9385 | 0.0024 | 0.9383 | 0.9413 | 0/12 |
| 2880 | 128 | 6 | 16 | 4 | 33.821 | 36.062 | 0.9368 | 0.0054 | 0.9370 | 0.9360 | 0/12 |
| 2880 | 128 | 7 | 1 | 1 | 38.928 | 41.786 | 0.9177 | 0.0101 | 0.9184 | 0.9177 | 2/12 |
| 2880 | 128 | 7 | 16 | 4 | 40.660 | 42.661 | 0.9685 | 0.0288 | 0.9685 | 0.9705 | 2/12 |
| 2880 | 128 | 8 | 1 | 1 | 42.718 | 46.018 | 0.9331 | 0.0234 | 0.9329 | 0.9413 | 1/12 |
| 2880 | 128 | 8 | 16 | 4 | 44.681 | 47.163 | 0.9488 | 0.0364 | 0.9551 | 0.9366 | 1/12 |

PASS on CPU 1 across 96 pairs and 1,470,976 checked scores.

## Stream

[Original JSON Lines and console](raw/stream.json.gz)

| K | Rows | Inputs | Banks | Input stride in vectors | Original µs | Compact µs | Ratio | MAD | Original first | Compact first | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2880 | 128 | 5 | 512 | 1 | 42.100 | 39.830 | 1.0674 | 0.0427 | 1.0662 | 1.0775 | 11/12 |
| 2880 | 128 | 6 | 512 | 1 | 47.080 | 46.470 | 1.0187 | 0.0293 | 1.0266 | 1.0144 | 8/12 |
| 2880 | 128 | 7 | 512 | 1 | 51.579 | 50.782 | 1.0098 | 0.0166 | 1.0098 | 1.0048 | 8/12 |
| 2880 | 128 | 8 | 512 | 1 | 52.879 | 54.067 | 0.9756 | 0.0166 | 0.9667 | 0.9825 | 1/12 |

PASS on CPU 1 across 48 pairs and 44,302,336 checked scores.

## Confirm

[Original JSON Lines and console](raw/confirm.json.gz)

| K | Rows | Inputs | Banks | Input stride in vectors | Original µs | Compact µs | Ratio | MAD | Original first | Compact first | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2880 | 128 | 8 | 1 | 1 | 44.473 | 47.233 | 0.9419 | 0.0210 | 0.9457 | 0.9391 | 5/24 |
| 2880 | 128 | 8 | 1 | 4 | 44.057 | 47.024 | 0.9333 | 0.0381 | 0.9328 | 0.9333 | 2/24 |
| 2880 | 128 | 8 | 512 | 1 | 53.878 | 54.470 | 0.9866 | 0.0271 | 0.9717 | 0.9902 | 6/24 |
| 2880 | 128 | 8 | 512 | 4 | 56.067 | 56.245 | 0.9959 | 0.0390 | 0.9794 | 1.0033 | 12/24 |
| 2880 | 64 | 8 | 1 | 1 | 21.479 | 22.808 | 0.9408 | 0.0120 | 0.9333 | 0.9416 | 2/24 |
| 2880 | 64 | 8 | 1 | 4 | 21.746 | 22.976 | 0.9536 | 0.0347 | 0.9688 | 0.9422 | 2/24 |
| 2880 | 64 | 8 | 512 | 1 | 27.880 | 28.189 | 0.9941 | 0.0203 | 0.9985 | 0.9805 | 11/24 |
| 2880 | 64 | 8 | 512 | 4 | 29.318 | 30.282 | 0.9697 | 0.0209 | 0.9669 | 0.9719 | 7/24 |

PASS on CPU 1 across 192 pairs and 78,796,800 checked scores.
