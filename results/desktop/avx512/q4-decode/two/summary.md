# Two-input Q4_K projection on AVX-512 VNNI

[Method](README.md) · [Clocks](timings.tsv) · [Build](receipt.json) · [Scores](check.log)

One Linux worker on AMD EPYC 9V74 80-Core Processor, logical CPU 0. A calls the original kernel for every output row. B writes both output arrays directly. These synthetic projections measure kernel time. Ratios above one favor B.

| Stream mean | Stream wins | A first | B first | Lowest median across all cases | Qualifies for a model trial |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.6530× | 5/48 | 0.6577× | 0.6467× | 0.4399× | No |

## Individual cases

Each strip contains 128 rows. Rates divide logical weight bytes by the median duration. The paired column uses eight A/B ratios. Each launch order has four pairs.

| Case | Width | Strips | Passes | A GB/s | B GB/s | Paired | B wins | A first | B first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stream | 1,024 | 911 | 1 | 8.02 | 6.03 | 0.7300× | 0/8 | 0.6544× | 0.7681× |
| Stream | 1,536 | 607 | 1 | 7.74 | 4.62 | 0.6062× | 0/8 | 0.6264× | 0.6062× |
| Stream | 2,560 | 365 | 1 | 10.24 | 4.92 | 0.4731× | 0/8 | 0.4946× | 0.4370× |
| Stream | 3,072 | 304 | 1 | 11.93 | 5.20 | 0.4399× | 0/8 | 0.4399× | 0.4973× |
| Stream | 8,960 | 105 | 1 | 8.38 | 6.89 | 0.8546× | 2/8 | 0.9001× | 0.8383× |
| Stream | 9,728 | 96 | 1 | 7.17 | 6.54 | 0.9847× | 3/8 | 1.0082× | 0.8624× |
| Repeat | 1,024 | 1 | 911 | 10.35 | 16.58 | 1.6476× | 8/8 | 1.7328× | 1.4165× |
| Repeat | 1,536 | 1 | 607 | 15.17 | 17.51 | 1.1979× | 6/8 | 1.1262× | 1.1979× |
| Repeat | 2,560 | 1 | 365 | 15.04 | 18.86 | 1.2477× | 8/8 | 1.2214× | 1.2989× |
| Repeat | 3,072 | 1 | 304 | 15.49 | 18.03 | 1.1533× | 6/8 | 1.1297× | 1.2109× |
| Repeat | 8,960 | 1 | 105 | 17.08 | 19.57 | 1.1494× | 8/8 | 1.1366× | 1.1667× |
| Repeat | 9,728 | 1 | 96 | 15.66 | 18.65 | 1.2284× | 8/8 | 1.3127× | 1.2009× |
