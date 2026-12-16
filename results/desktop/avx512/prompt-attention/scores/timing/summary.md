# Fully visible score tiles on one logical CPU

[Method](README.md) · [Raw timings](native.tsv) · [Compiler and hashes](record.json)

Linux CPU 2. Times are median nanoseconds per tile. Ratios divide A by B. A performs the original clear, product, scale and zero-mask addition. B uses the fused score operation. The order columns divide total times in each launch order. The calibration intervals are excluded.

| Rows | Tiles per arm per pair | A ns | B ns | Median paired | B wins | A first | B first | Overall |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 14,040 | 12,210.2 | 11,394.3 | 1.0493× | 8/8 | 1.0870× | 1.0384× | 1.0621× |
| 22 | 45,488 | 4,131.9 | 3,964.7 | 1.0415× | 7/8 | 0.9931× | 1.0682× | 1.0296× |
