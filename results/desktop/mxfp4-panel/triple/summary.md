| Rows | Banks | Input spacing | Original µs | Triple µs | Original GB/s | Triple GB/s | Ratio | MAD | Original first | Triple first | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 1 | 1 | 46.566 | 38.159 | 2.103 | 2.566 | 1.2196 | 0.0283 | 1.2090 | 1.2434 | 12/12 |
| 64 | 512 | 1 | 60.031 | 61.435 | 1.631 | 1.594 | 0.9361 | 0.0623 | 0.9141 | 0.9538 | 3/12 |
| 64 | 1 | 4 | 53.021 | 42.123 | 1.847 | 2.325 | 1.2178 | 0.0497 | 1.1878 | 1.2628 | 11/12 |
| 64 | 512 | 4 | 62.337 | 60.089 | 1.571 | 1.630 | 1.0086 | 0.0548 | 1.0430 | 0.9711 | 6/12 |
| 128 | 1 | 1 | 90.773 | 71.923 | 2.157 | 2.723 | 1.2716 | 0.0453 | 1.2543 | 1.2716 | 12/12 |
| 128 | 512 | 1 | 109.051 | 107.514 | 1.796 | 1.822 | 1.0122 | 0.0508 | 1.0216 | 0.9884 | 7/12 |
| 128 | 1 | 4 | 88.022 | 70.723 | 2.225 | 2.769 | 1.2279 | 0.0389 | 1.1907 | 1.2624 | 10/12 |
| 128 | 512 | 4 | 110.276 | 115.384 | 1.776 | 1.697 | 1.0055 | 0.0601 | 0.9855 | 1.0055 | 6/12 |

Rates count one logical copy of the MXFP4 weight strip per visit. They exclude activations and repeated loads.

Across the 48 streaming pairs, the geometric mean ratio was 0.9244× with 22 wins. The original-first median was 1.0086× and the triple-first median was 0.9735×. The lowest of the eight case medians was 0.9361×.

PASS on CPU 1 across 96 pairs and 81,948,672 checked scores. The model trial gate is CLOSED.
