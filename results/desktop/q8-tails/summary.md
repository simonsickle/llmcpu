# Qwen3 0.6B Q8_0 prompt measurements

[Setup and limits](README.md) · [Native checks](native/receipt.json)

A uses the existing remainder path. B permits the padded panel. The ratio divides A time by B time within the same round. Above one favors B. The wall times are separate medians. A first and B first split ratios by launch order.

## [Two-step diagnostic](raw/q8tails54-smoke.json)

8 measured pairs and one warm-up pair per length. The driver compared 6,077,440 FP32 values with each length’s first A result, counting repeated calls. The [console output](raw/q8tails54-smoke.log) omits warm-ups.

| Tokens | A ms | B ms | Ratio (wins) | A first | B first | Tail calls | Accepted |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 66.581 | 77.414 | 0.860× (0/2) | 0.861× | 0.859× | 2,799 | 2,799 |
| 16 | 85.178 | 86.187 | 0.992× (1/2) | 1.046× | 0.939× | 0 | 0 |
| 28 | 153.160 | 129.527 | 1.185× (2/2) | 1.090× | 1.279× | 2,799 | 2,799 |
| 31 | 154.171 | 129.576 | 1.190× (2/2) | 1.189× | 1.190× | 2,799 | 2,799 |

The second step uses one input token in both arms. Its spread shows variation outside the new path. Two pairs are a functional check.

| Tokens | Second step ratio | Two steps combined |
|---:|---:|---:|
| 12 | 1.023× | 0.898× |
| 16 | 1.047× | 1.002× |
| 28 | 0.383× | 0.858× |
| 31 | 0.872× | 1.132× |

## [Short prompts](raw/q8tails54-main.json)

96 measured pairs and one warm-up pair per length. The driver compared 30,994,944 FP32 values with each length’s first A result, counting repeated calls. The [console output](raw/q8tails54-main.log) omits warm-ups.

| Tokens | A ms | B ms | Ratio (wins) | A first | B first | Tail calls | Accepted |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 53.616 | 46.817 | 1.001× (4/8) | 0.975× | 1.001× | 0 | 0 |
| 12 | 44.233 | 67.746 | 0.696× (1/8) | 0.696× | 0.656× | 2,799 | 2,799 |
| 13 | 54.417 | 70.029 | 0.713× (1/8) | 0.713× | 0.736× | 2,799 | 2,799 |
| 14 | 61.566 | 71.074 | 0.824× (2/8) | 0.787× | 0.854× | 2,799 | 2,799 |
| 15 | 60.609 | 70.488 | 0.836× (3/8) | 0.836× | 0.911× | 2,799 | 2,799 |
| 16 | 70.789 | 65.712 | 1.021× (6/8) | 1.013× | 1.052× | 0 | 0 |
| 27 | 116.625 | 104.958 | 1.151× (6/8) | 1.107× | 1.151× | 0 | 0 |
| 28 | 118.540 | 106.001 | 1.062× (7/8) | 1.089× | 1.044× | 2,799 | 2,799 |
| 29 | 120.523 | 105.620 | 1.050× (5/8) | 0.978× | 1.112× | 2,799 | 2,799 |
| 30 | 133.187 | 107.475 | 1.254× (8/8) | 1.352× | 1.146× | 2,799 | 2,799 |
| 31 | 122.796 | 113.365 | 1.042× (4/8) | 0.960× | 1.239× | 2,799 | 2,799 |
| 32 | 119.707 | 120.796 | 0.945× (2/8) | 0.991× | 0.928× | 0 | 0 |

Each group pools all 32 paired ratios across four lengths.

* Unchanged controls gave 1.017× (18/32).
* 12–15 tokens gave 0.745× (7/32).
* 28–31 tokens gave 1.100× (24/32).
