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
