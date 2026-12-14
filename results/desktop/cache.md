# Cache and memory measurements

The [raw samples](cache/) include the latency, bandwidth and blocking measurements. The Windows cache topology reports the following data and unified caches. Two logical processors on a performance core share its L1 and L2. Four efficiency cores share each 4 MiB L2. Hardware cache miss counters were unavailable in this session.

| Level | Instances | Each KiB | Line bytes | Ways | Logical processors per cache |
|---|---:|---:|---:|---:|---:|
| L1 | 16 | 32 | 64 | 8 | 1 |
| L1 | 8 | 48 | 64 | 12 | 2 |
| L2 | 8 | 2,048 | 64 | 16 | 2 |
| L2 | 4 | 4,096 | 64 | 16 | 4 |
| L3 | 1 | 36,864 | 64 | 12 | 32 |

## Time to a dependent load

Each worker traverses a random cycle of private 64-byte lines. The address of the next load comes from the previous load. The table reports median nanoseconds across five samples, using the slowest worker per sample. The times include address translation, system activity and competition for shared caches. These measurements do not give a hardware miss rate.

| KiB per worker | One P core | One E core | Four E cores sharing L2 | Eight P cores |
|---:|---:|---:|---:|---:|
| 16 | 0.91 | 0.70 | 0.70 | 0.93 |
| 24 | 0.91 | 0.71 | 0.71 | 0.93 |
| 32 | 0.91 | 0.72 | 0.72 | 0.94 |
| 40 | 0.91 | 4.66 | 4.66 | 1.09 |
| 48 | 0.92 | 4.66 | 4.66 | 1.68 |
| 64 | 2.92 | 4.66 | 4.66 | 3.07 |
| 96 | 2.92 | 4.66 | 4.66 | 2.96 |
| 128 | 2.92 | 4.66 | 4.66 | 2.92 |
| 256 | 2.92 | 5.22 | 5.26 | 2.93 |
| 512 | 3.27 | 5.98 | 6.00 | 3.28 |
| 768 | 3.55 | 6.24 | 6.26 | 3.57 |
| 1,024 | 3.72 | 6.37 | 8.55 | 3.73 |
| 1,536 | 3.88 | 6.53 | 16.66 | 3.90 |
| 2,048 | 4.04 | 6.71 | 17.22 | 5.41 |
| 2,560 | 10.36 | 6.66 | 17.26 | 12.20 |
| 3,072 | 13.34 | 6.65 | 17.28 | 14.88 |
| 4,096 | 13.91 | 9.22 | 17.34 | 16.94 |
| 5,120 | 14.08 | 14.02 | 17.86 | 23.71 |
| 8,192 | 14.90 | 17.29 | 31.88 | 49.94 |
| 16,384 | 17.96 | 25.65 | 84.91 | 72.46 |
| 24,576 | 53.33 | 48.99 | 87.03 | — |
| 32,768 | 49.53 | 70.58 | 88.54 | — |
| 36,864 | 39.96 | 64.54 | — | — |
| 40,960 | 62.31 | 73.55 | — | — |
| 49,152 | 52.59 | 89.38 | — | — |
| 65,536 | 79.21 | 86.62 | — | — |
| 98,304 | 78.02 | 89.73 | — | — |
| 131,072 | 79.84 | 92.73 | — | — |

## Streaming bandwidth

An AVX2 read visits every cache line in a 2 GiB buffer rounded down to complete 576 KiB expert-sized slabs. Nine timed passes follow an untimed warm-up. The shuffled test randomizes slab order while reading each slab sequentially. Values are decimal GB/s.

| Logical mask | Workers | Sequential | Shuffled slabs |
|---|---:|---:|---:|
| 0x1 | 1 | 30.69 | 29.39 |
| 0x5555 | 8 | 91.21 | 92.07 |
| 0xffff5555 | 24 | 94.11 | 94.51 |
| 0xffffffff | 32 | 95.60 | 95.21 |

## Individual CPU operations

These [native checks](cache/operators/) run in processes restricted to one thread per performance core (`0x5555`) or eight efficiency cores (`0xff0000`). The timed loops below are serial. The multi-worker runs check correctness separately. The measured speedups apply to one operation. See [end-to-end latency](latency.md) for complete requests.

| Affinity | Operation | Before µs | After µs | Speedup |
|---|---|---:|---:|---:|
| 0x5555 | Top 8 of 128 | 0.601 | 0.114 | 5.26× |
| 0x5555 | Top 8 of 256 | 1.526 | 0.231 | 6.62× |
| 0x5555 | Top 10 of 248,320 | 103.505 | 17.190 | 6.02× |
| 0x5555 | Filter 248,320 rows | 1412.933 | 115.848 | 12.20× |
| 0xff0000 | Top 8 of 128 | 1.002 | 0.204 | 4.91× |
| 0xff0000 | Top 8 of 256 | 2.529 | 0.394 | 6.41× |
| 0xff0000 | Top 10 of 248,320 | 226.214 | 30.859 | 7.33× |
| 0xff0000 | Filter 248,320 rows | 2242.711 | 289.979 | 7.73× |

The top-eight test starts from a full sort, top ten from a partial sort. Both use distinct scores. In a separate test the fast path certified 998 of 1,880 deliberately varied rows and deferred ambiguous cases to the ordinary selector. The vocabulary filter measures testing bounds, collecting candidates and distributing work. It excludes all matrix products and matched 1,620 masks and worker partitions.

| Affinity | Shared KV median | Range | Tanh setup ms | Sigmoid setup ms |
|---|---:|---:|---:|---:|
| 0x5555 | 1.81× | 1.63–2.17× | 110.5 | 111.8 |
| 0xff0000 | 1.75× | 1.47–2.13× | 758.2 | 486.9 |

Shared KV measures 24 combinations of widths 128 and 256, two to eight queries per key head, and three attention patterns over 544 positions. Each measurement uses the median of nine runs with eleven calls per run. Both implementations matched in 832 partial or output tests and 32 full graphs. Tanh and sigmoid setup are one-time checks against the local scalar library. The gate test covered 255,861,824 values and found 15,364 positive input patterns needing special handling. The sigmoid test covered 285,222,464 values. [Matrix details](matrix-methods.md) explain the fallbacks.

## Assembly throughput at different working-set sizes

Each pinned worker reads a private set of synthetic weights with the same 2,048-element activation vector on every sweep. Sizes round down to complete eight-row tiles. The table shows actual per-worker weight KiB and aggregate decimal GB/s of weights processed by the single-token kernels. It excludes activation and output bytes from the numerator. Hot weights can be processed faster than the DRAM read rate. Every sample includes at least 16 MiB of weight processing per worker. Rates use the median of five wall times.

| Q4_K KiB | One P | One E | Eight P | Q8_0 KiB | One P | One E | Eight P |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 18 | 73.65 | 20.77 | 462.26 | 17 | 52.99 | 22.07 | 400.27 |
| 27 | 73.77 | 20.85 | 462.32 | 17 | 53.14 | 22.07 | 395.55 |
| 36 | 73.76 | 20.13 | 461.97 | 34 | 52.39 | 20.62 | 401.23 |
| 45 | 70.43 | 20.40 | 559.94 | 34 | 51.73 | 22.08 | 411.43 |
| 54 | 68.11 | 20.65 | 533.65 | 51 | 49.94 | 20.76 | 409.03 |
| 72 | 68.03 | 20.72 | 543.35 | 68 | 49.99 | 21.90 | 407.31 |
| 144 | 67.73 | 20.62 | 541.17 | 136 | 50.03 | 20.64 | 405.80 |
| 288 | 67.59 | 20.71 | 539.00 | 272 | 49.96 | 21.32 | 406.34 |
| 576 | 69.93 | 20.86 | 537.26 | 561 | 49.98 | 20.74 | 404.08 |
| 1,152 | 73.82 | 20.75 | 557.97 | 1,139 | 51.81 | 22.42 | 407.93 |
| 1,728 | 73.97 | 20.95 | 529.39 | 1,717 | 52.10 | 20.64 | 386.95 |
| 2,304 | 70.14 | 20.95 | 404.70 | 2,295 | 51.24 | 22.34 | 379.91 |
| 3,456 | 52.80 | 20.67 | 320.56 | 3,451 | 36.60 | 20.75 | 329.34 |
| 4,608 | 61.72 | 18.87 | 259.93 | 4,607 | 50.27 | 22.14 | 274.18 |
| 9,216 | 63.85 | 18.03 | 103.80 | 9,214 | 45.60 | 20.56 | 87.63 |
| 18,432 | 43.34 | 17.81 | 83.73 | 18,428 | 35.70 | 20.36 | 62.29 |
| 36,864 | 21.83 | 9.78 | 84.37 | 36,856 | 26.67 | 12.76 | 85.13 |
| 73,728 | 19.32 | 8.70 | 81.36 | 73,712 | 22.79 | 10.44 | 81.25 |
| 131,067 | 18.92 | 8.60 | 76.01 | 131,070 | 22.18 | 10.32 | 85.39 |

## Paired Q4_K dot products

The original assembly, 24-bit records and paired nibbles read the same number of weight bytes. All three use the same synthetic weights and activation. Every warm-up and timed batch must reproduce the reference FP32 outputs and guards. Packing time is excluded.

Each sweep visits every eight-row tile in its layout. The first working set uses four tiles. The others round 576 KiB, 8 MiB and 72 MiB down to whole tiles. Each sample warms its layout and times at least 16 MiB of work. Each of the six execution orders appears twice.

Rates use the median time per layout and count only weight bytes. A speedup above one favors the alternate assembly. It is the median of twelve ratios against the original in the same round. Wins count strictly faster samples. The large set exceeds the 36 MiB shared cache. These are single-worker measurements, with no other inference running.

### One P-core on mask `0x4`

| Width | Weight KiB | Original GB/s | Records GB/s | Paired GB/s | Records speedup | Wins | Paired speedup | Wins |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 9.0 | 81.41 | 91.41 | 101.19 | 1.123× | 12/12 | 1.243× | 11/12 |
| 512 | 576.0 | 75.12 | 84.09 | 89.86 | 1.128× | 12/12 | 1.204× | 12/12 |
| 512 | 8,190.0 | 60.99 | 60.01 | 59.22 | 1.003× | 6/12 | 1.033× | 8/12 |
| 512 | 73,728.0 | 26.56 | 26.81 | 26.91 | 1.018× | 10/12 | 1.008× | 6/12 |
| 2,048 | 36.0 | 82.40 | 92.06 | 102.34 | 1.117× | 12/12 | 1.242× | 12/12 |
| 2,048 | 576.0 | 82.18 | 91.49 | 100.71 | 1.116× | 12/12 | 1.228× | 12/12 |
| 2,048 | 8,190.0 | 68.83 | 72.49 | 71.92 | 1.048× | 10/12 | 1.034× | 10/12 |
| 2,048 | 73,728.0 | 27.54 | 27.00 | 27.13 | 1.000× | 6/12 | 1.008× | 7/12 |
| 2,304 | 40.5 | 82.41 | 91.73 | 102.23 | 1.113× | 12/12 | 1.240× | 12/12 |
| 2,304 | 567.0 | 82.19 | 91.73 | 101.01 | 1.115× | 12/12 | 1.227× | 12/12 |
| 2,304 | 8,191.1 | 68.19 | 70.94 | 73.21 | 1.031× | 10/12 | 1.066× | 11/12 |
| 2,304 | 73,720.1 | 28.38 | 29.29 | 29.16 | 1.045× | 9/12 | 1.025× | 9/12 |
| 5,120 | 90.0 | 82.41 | 91.66 | 100.15 | 1.112× | 12/12 | 1.217× | 12/12 |
| 5,120 | 562.5 | 82.31 | 91.57 | 100.29 | 1.112× | 12/12 | 1.219× | 12/12 |
| 5,120 | 8,190.0 | 69.82 | 71.04 | 72.97 | 1.028× | 7/12 | 1.045× | 9/12 |
| 5,120 | 73,710.0 | 28.88 | 29.00 | 29.09 | 1.013× | 7/12 | 1.009× | 9/12 |
| 17,408 | 306.0 | 82.14 | 91.41 | 99.68 | 1.112× | 12/12 | 1.213× | 12/12 |
| 17,408 | 535.5 | 82.30 | 91.29 | 98.77 | 1.109× | 12/12 | 1.201× | 10/12 |
| 17,408 | 8,185.5 | 68.96 | 71.38 | 72.60 | 1.048× | 9/12 | 1.045× | 12/12 |
| 17,408 | 73,669.5 | 28.32 | 28.82 | 28.94 | 1.010× | 9/12 | 1.023× | 10/12 |

### One E-core on mask `0x10000`

| Width | Weight KiB | Original GB/s | Records GB/s | Paired GB/s | Records speedup | Wins | Paired speedup | Wins |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 9.0 | 22.01 | 26.10 | 25.68 | 1.183× | 12/12 | 1.168× | 12/12 |
| 512 | 576.0 | 21.92 | 25.45 | 25.50 | 1.158× | 12/12 | 1.165× | 11/12 |
| 512 | 8,190.0 | 18.06 | 20.69 | 20.20 | 1.164× | 12/12 | 1.129× | 11/12 |
| 512 | 73,728.0 | 8.48 | 9.27 | 9.36 | 1.118× | 11/12 | 1.106× | 9/12 |
| 2,048 | 36.0 | 22.22 | 25.86 | 25.42 | 1.162× | 11/12 | 1.144× | 12/12 |
| 2,048 | 576.0 | 22.17 | 25.77 | 25.54 | 1.160× | 11/12 | 1.150× | 12/12 |
| 2,048 | 8,190.0 | 18.43 | 21.97 | 21.36 | 1.207× | 12/12 | 1.151× | 12/12 |
| 2,048 | 73,728.0 | 8.71 | 9.95 | 10.02 | 1.156× | 12/12 | 1.144× | 9/12 |
| 2,304 | 40.5 | 22.14 | 25.65 | 25.58 | 1.163× | 9/12 | 1.157× | 12/12 |
| 2,304 | 567.0 | 22.12 | 25.52 | 25.63 | 1.159× | 12/12 | 1.160× | 12/12 |
| 2,304 | 8,191.1 | 18.49 | 22.48 | 21.68 | 1.201× | 12/12 | 1.169× | 10/12 |
| 2,304 | 73,720.1 | 8.77 | 9.60 | 10.02 | 1.098× | 12/12 | 1.178× | 8/12 |
| 5,120 | 90.0 | 22.11 | 25.99 | 25.49 | 1.171× | 12/12 | 1.154× | 12/12 |
| 5,120 | 562.5 | 22.28 | 26.06 | 25.48 | 1.173× | 12/12 | 1.145× | 12/12 |
| 5,120 | 8,190.0 | 18.54 | 21.74 | 23.39 | 1.170× | 12/12 | 1.277× | 12/12 |
| 5,120 | 73,710.0 | 8.63 | 9.75 | 9.73 | 1.115× | 12/12 | 1.115× | 11/12 |
| 17,408 | 306.0 | 22.07 | 25.84 | 25.56 | 1.175× | 11/12 | 1.160× | 12/12 |
| 17,408 | 535.5 | 22.12 | 25.79 | 25.52 | 1.164× | 12/12 | 1.153× | 12/12 |
| 17,408 | 8,185.5 | 18.48 | 21.25 | 21.15 | 1.152× | 12/12 | 1.182× | 12/12 |
| 17,408 | 73,669.5 | 8.73 | 9.49 | 10.35 | 1.093× | 12/12 | 1.178× | 12/12 |

## Reusing expert weights

A worker handles a task of up to 64 neurons. An inner strip limits the weights revisited for successive tokens routed to that expert. The first and last runs use the whole task. Each server warms once on the full prompt. The script checks all input and output token hashes for equality. The final column gives the percentage of whole-task elapsed time saved. Small differences can reflect timing noise.

| Model | In → out | Rows per strip | Trials | TTFT s | End s | Min–max s | Time saved |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen4 | 512 → 8 | whole task | 6 | 3.403 | 3.792 | 3.693–4.176 | +0.0% |
| qwen4 | 512 → 8 | 8 | 3 | 3.530 | 3.889 | 3.728–3.904 | -2.6% |
| qwen4 | 512 → 8 | 16 | 3 | 3.339 | 3.709 | 3.669–3.842 | +2.2% |
| qwen4 | 512 → 8 | 32 | 3 | 3.359 | 3.707 | 3.699–3.785 | +2.3% |
| inkling2 | 512 → 8 | whole task | 6 | 4.607 | 5.057 | 4.898–5.096 | +0.0% |
| inkling2 | 512 → 8 | 8 | 3 | 4.429 | 4.859 | 4.823–4.972 | +3.9% |
| inkling2 | 512 → 8 | 16 | 3 | 4.428 | 4.877 | 4.844–5.006 | +3.6% |
| inkling2 | 512 → 8 | 32 | 3 | 4.475 | 4.910 | 4.892–4.956 | +2.9% |
