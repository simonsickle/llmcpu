# AVX-512 Q4_0 partial-panel checks

[Protocol](README.md) · [Input and build identities](inputs.json) · [Report hashes](SHA256SUMS)

The combined native mode checked 317,168 direct scores and 445,088 scores with guard pages. The two suites repeat shapes under different rounding modes.

The archive includes 2 of 4 profiler series with 192 prompt evaluations. Excluding the initial reference at each length in each series, 180 full final-position vectors (27,348,480 FP32 values) matched byte for byte. These are repeated comparisons on fixed token suffixes.

The [two-pair smoke check](raw/tails54-smoke.log) at 15 and 31 tokens matched both archived production vectors. Smoke times are excluded from the tables.

## Both kinds of projection · mode 3

[Original reports](raw/tails54-3) · [Console](raw/tails54-3.log)

Median of the six length-specific wall ratios with padding **1.0498×**. Median of the four unchanged ratios **0.9941×**. Lengths 15, 16, 31, 32 match the earlier production build.

| Tokens | A ms | B ms | Paired wall | Paired CPU | A first | B first | Four calls |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 126.204 | 102.706 | 1.0457× (4/8) | 1.0512× (5/8) | 0.9687× | 1.1468× | 1.0605× (3/4) |
| 12 | 104.351 | 133.655 | 0.7945× (1/8) | 0.8135× (1/8) | 0.8137× | 0.7742× | 0.8042× (0/4) |
| 15 | 146.380 | 161.296 | 0.8464× (2/8) | 0.8509× (2/8) | 0.8608× | 0.8464× | 0.8383× (1/4) |
| 16 | 152.433 | 168.717 | 0.9874× (3/8) | 0.9683× (3/8) | 1.0577× | 0.8923× | 1.0045× (2/4) |
| 27 | 223.078 | 227.862 | 0.9824× (3/8) | 0.9820× (3/8) | 0.9203× | 1.0093× | 0.9618× (1/4) |
| 28 | 246.451 | 228.722 | 1.0172× (5/8) | 1.0130× (5/8) | 1.1071× | 1.0042× | 1.0435× (3/4) |
| 31 | 250.475 | 207.934 | 1.1490× (6/8) | 1.1407× (6/8) | 1.1718× | 1.1376× | 1.1762× (3/4) |
| 32 | 213.836 | 217.276 | 1.0008× (4/8) | 1.0068× (4/8) | 0.8535× | 1.0808× | 0.9588× (1/4) |
| 47 | 357.828 | 326.621 | 1.0824× (6/8) | 1.0832× (6/8) | 1.1675× | 0.9944× | 1.1237× (4/4) |
| 63 | 461.924 | 387.965 | 1.1572× (7/8) | 1.1573× (7/8) | 1.1754× | 1.1406× | 1.1405× (4/4) |

## Observed panels per padded B call

Each row counts actual calls. Capacity declines retry after ordinary full groups. A and all unchanged controls have zero padded calls and zero capacity declines.

| Mode | Tokens | Ordinary padded | Split padded ×1 | Split padded ×2 | Normal split ×1 | Normal split ×2 | Capacity declines |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 12 | 4,728 | 729 | 0 | 0 | 0 | 0 |
| 3 | 15 | 4,728 | 729 | 0 | 0 | 0 | 0 |
| 3 | 28 | 4,728 | 0 | 729 | 0 | 0 | 0 |
| 3 | 31 | 4,728 | 0 | 729 | 0 | 0 | 0 |
| 3 | 47 | 4,728 | 729 | 0 | 0 | 729 | 729 |
| 3 | 63 | 4,728 | 0 | 729 | 0 | 729 | 5,127 |

A suppresses only the experimental gate. B permits the selected mode. Ratios above one favor B. Medians of elapsed times, paired ratios and four-call ratios are computed independently. Each length contributes equally to the two descriptive medians. They do not estimate an application workload.
