# Four Q4_K inputs and four weight streams

[Procedure](README.md) · [All 504 intervals](timings.tsv) · [Reference checks](check.log) · [Build](receipt.json)

These synthetic projections ran on one Linux worker (AMD EPYC 9V74 80-Core Processor, CPU 0). The first three ratios are geometric means across six streaming shapes. The lowest ratio covers all 14 cases. Qualification calls for a separate full-model trial.

| Loop | Paired | Original first | New first | Stream wins | Lowest | Qualifies |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| split | 1.1995× | 1.1706× | 1.2492× | 59/72 | 1.0122× | Yes |
| word | 1.1571× | 1.1574× | 1.1611× | 53/72 | 0.9513× | No |

Each case compares the original four-input kernel (A) with one candidate (B) over 12 pairs. Paired is the median of A time divided by B time within a round. Values above one favor B. Rates divide logical weight bytes by median elapsed time. Timings include activation preparation and stores. They exclude checking the scores.

## split

| Weights | Columns | Rows per strip | A GB/s | B GB/s | Paired | B wins | A first | B first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stream | 1,024 | 128 | 6.72 | 7.81 | 1.1876× | 11/12 | 1.1420× | 1.2447× |
| Stream | 1,536 | 128 | 7.51 | 8.73 | 1.1340× | 11/12 | 1.0966× | 1.1863× |
| Stream | 2,560 | 128 | 8.80 | 8.80 | 1.0122× | 7/12 | 0.9768× | 1.0249× |
| Stream | 3,072 | 128 | 7.97 | 8.20 | 1.0381× | 6/12 | 0.9747× | 1.1651× |
| Stream | 8,960 | 128 | 5.05 | 7.83 | 1.5045× | 12/12 | 1.4893× | 1.5505× |
| Stream | 9,728 | 128 | 4.93 | 7.04 | 1.3993× | 12/12 | 1.4486× | 1.3900× |
| Stream | 8,960 | 64 | 4.93 | 7.39 | 1.4880× | 12/12 | 1.4689× | 1.5224× |
| Stream | 9,728 | 64 | 5.18 | 7.60 | 1.4848× | 12/12 | 1.4899× | 1.4512× |
| Reuse | 1,024 | 128 | 9.56 | 10.63 | 1.0980× | 10/12 | 1.0753× | 1.1189× |
| Reuse | 1,536 | 128 | 9.92 | 10.64 | 1.0731× | 11/12 | 1.0936× | 1.0525× |
| Reuse | 2,560 | 128 | 10.23 | 10.92 | 1.0640× | 9/12 | 1.0389× | 1.1240× |
| Reuse | 3,072 | 128 | 10.48 | 11.11 | 1.0393× | 10/12 | 1.0766× | 1.0393× |
| Reuse | 8,960 | 128 | 9.76 | 10.83 | 1.0953× | 11/12 | 1.0551× | 1.2097× |
| Reuse | 9,728 | 128 | 10.34 | 10.86 | 1.0703× | 9/12 | 1.0453× | 1.1137× |

## word

| Weights | Columns | Rows per strip | A GB/s | B GB/s | Paired | B wins | A first | B first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stream | 1,024 | 128 | 6.72 | 7.32 | 1.1264× | 9/12 | 1.1116× | 1.1516× |
| Stream | 1,536 | 128 | 7.51 | 8.42 | 1.0803× | 10/12 | 1.1038× | 1.0554× |
| Stream | 2,560 | 128 | 8.80 | 8.39 | 0.9513× | 4/12 | 0.9409× | 0.9837× |
| Stream | 3,072 | 128 | 7.97 | 8.24 | 0.9997× | 6/12 | 1.0011× | 0.9997× |
| Stream | 8,960 | 128 | 5.05 | 7.44 | 1.4599× | 12/12 | 1.4599× | 1.4427× |
| Stream | 9,728 | 128 | 4.93 | 7.16 | 1.4208× | 12/12 | 1.4245× | 1.4208× |
| Stream | 8,960 | 64 | 4.93 | 7.52 | 1.5017× | 12/12 | 1.5017× | 1.4977× |
| Stream | 9,728 | 64 | 5.18 | 7.42 | 1.3962× | 12/12 | 1.4083× | 1.3806× |
| Reuse | 1,024 | 128 | 9.56 | 10.62 | 1.0896× | 11/12 | 1.1117× | 1.0896× |
| Reuse | 1,536 | 128 | 9.92 | 10.71 | 1.0667× | 11/12 | 1.0832× | 1.0613× |
| Reuse | 2,560 | 128 | 10.23 | 11.01 | 1.0826× | 9/12 | 1.0760× | 1.0957× |
| Reuse | 3,072 | 128 | 10.48 | 10.93 | 1.0576× | 8/12 | 1.0639× | 1.0575× |
| Reuse | 8,960 | 128 | 9.76 | 11.04 | 1.1027× | 9/12 | 1.0735× | 1.1363× |
| Reuse | 9,728 | 128 | 10.34 | 10.73 | 1.0641× | 10/12 | 1.0946× | 1.0384× |
