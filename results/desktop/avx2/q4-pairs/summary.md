# AVX2 single-row and two-row measurements

[Protocol and replay](README.md) · [Commands and output](raw.log) · [Kernel](kernel.inc)

Both calling conventions passed 1,176 guarded cases each. Each compared 23,016 output values bit for bit between kernels and checked 3,360 of them against a scalar calculation.

Each row summarizes eight pairs on one logical CPU. The times include input packing. A block contains 256 weights. Ratios divide single-row time by two-row time in each pair. Above one favors two rows. The last two columns separate the launch orders.

## Logical CPU 1

| Weights per row | Rows | Single ns/block | Two rows ns/block | Median paired ratio | Two-row wins | Single first | Two rows first |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 | 8,960 | 5.847 | 5.802 | 1.020× | 6/8 | 1.020× | 1.036× |
| 8,960 | 1,536 | 5.610 | 5.510 | 0.987× | 3/8 | 0.963× | 1.088× |
| 2,560 | 9,728 | 6.956 | 10.180 | 0.692× | 0/8 | 0.686× | 0.738× |
| 9,728 | 2,560 | 5.909 | 9.522 | 0.612× | 1/8 | 0.642× | 0.607× |

These are repeated, synthetic weight strips. Model loading, attention, prompt processing and synchronization across workers fall outside these measurements. A model benchmark is needed to estimate token throughput.

## Logical CPU 1, repeat

[Timing log](again.log)

| Weights per row | Rows | Single ns/block | Two rows ns/block | Median paired ratio | Two-row wins | Single first | Two rows first |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 | 8,960 | 6.461 | 6.375 | 0.989× | 4/8 | 0.958× | 1.042× |
| 8,960 | 1,536 | 5.815 | 5.974 | 0.985× | 4/8 | 0.985× | 0.898× |
| 2,560 | 9,728 | 6.746 | 9.816 | 0.707× | 0/8 | 0.707× | 0.718× |
| 9,728 | 2,560 | 5.896 | 7.282 | 0.798× | 0/8 | 0.797× | 0.863× |

## Logical CPU 2

[Timing log](second-cpu.log)

| Weights per row | Rows | Single ns/block | Two rows ns/block | Median paired ratio | Two-row wins | Single first | Two rows first |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,536 | 8,960 | 5.877 | 5.690 | 1.041× | 6/8 | 1.034× | 1.045× |
| 8,960 | 1,536 | 5.287 | 5.282 | 0.996× | 3/8 | 0.981× | 1.022× |
| 2,560 | 9,728 | 5.871 | 7.403 | 0.801× | 0/8 | 0.702× | 0.833× |
| 9,728 | 2,560 | 5.392 | 6.894 | 0.866× | 0/8 | 0.786× | 0.872× |
