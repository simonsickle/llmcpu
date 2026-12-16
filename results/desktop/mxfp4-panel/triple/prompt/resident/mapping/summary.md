# GPT-OSS 20B prompt timing with file-cache observations

[Method](README.md) · [Pilot](../../summary.md) · [First repeat](../summary.md) · [Second repeat](../repeat/summary.md) · [Statistics](captures.json) · [Raw observations](raw/resident.json.gz) · [Log](raw/resident.log.gz)

**The run did not meet the full residency criterion. All pairs are included.** The loader saw 2,956,438 of 2,956,438 pages after hashing. The initial memory budget was 12,657.8 MiB against a requirement of 12,124.6 MiB. Shared memory ranged from 3,584.6 to 3,584.7 MiB under a cgroup limit of 16,384.0 MiB. The servers recorded 32 major faults and 151,552 bytes of storage reads between the first and last sample. The entire cgroup recorded 7 major faults. Snapshots cannot establish what stayed in memory between them.

A uses the standard mapped path. B enables the three-row AVX-512 VNNI kernel. B first reported it at 128 prompt tokens. Inputs, generated IDs and text matched the pilot by digest. Each setting evaluated 6,281 input tokens and generated 120 tokens across 15 requests, including warm-up. No prompt tokens were reused.

| Requests | All pages present | Most missing pages | Active major faults | Active reads, bytes |
| --- | ---: | ---: | ---: | ---: |
| Warm-up | 11/12 | 1 | 26 | 8,192 |
| 128 A | 0/12 | 3 | 1 | 4,096 |
| 128 B | 0/12 | 3 | 0 | 0 |
| 767 A | 0/12 | 29,069 | 2 | 69,632 |
| 767 B | 0/12 | 4,767 | 3 | 69,632 |

The separate read-only view saw 2,956,438 model pages before the run and 2,927,369 after it. These observations bracket the original 61 page checks.

## Prompt processing in each run

Rates divide prompt length by median server prompt time. Each ratio compares A with B within the same run. The pilot had no page samples. Changes between runs cannot be attributed to file residency alone.

| Prompt | Run | A tokens/s | B tokens/s | Paired A/B | B wins | A first | B first |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Pilot | 19.69 | 20.42 | 1.0911× | 3/6 | 0.9591× | 1.2434× |
| 128 | First repeat | 48.30 | 46.24 | 0.9254× | 2/6 | 0.8382× | 0.9911× |
| 128 | Second repeat | 40.28 | 42.09 | 1.0963× | 5/6 | 1.0838× | 1.1088× |
| 128 | Mapped view | 46.45 | 49.24 | 1.0840× | 5/6 | 1.1185× | 1.0331× |
| 767 | Pilot | 26.82 | 29.63 | 1.1474× | 5/6 | 1.2230× | 1.0327× |
| 767 | First repeat | 46.05 | 50.71 | 1.1085× | 6/6 | 1.0799× | 1.1241× |
| 767 | Second repeat | 42.71 | 47.87 | 1.0800× | 5/6 | 1.0114× | 1.1486× |
| 767 | Mapped view | 45.05 | 51.69 | 1.1512× | 6/6 | 1.1855× | 1.1264× |

## Intervals with an open mapping

Times are medians in milliseconds. Paired A/B is the median of six time ratios. Values above one favor B. Overall divides the sums of all six times per setting.

| Prompt | Interval | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | First token | 2,756.75 | 2,601.20 | 1.0840× | 5/6 | 1.1183× | 1.0331× | 1.0625× |
| 128 | Server prompt | 2,755.65 | 2,599.59 | 1.0840× | 5/6 | 1.1185× | 1.0331× | 1.0625× |
| 128 | Complete request | 3,420.54 | 3,216.21 | 1.0649× | 5/6 | 1.0670× | 1.0350× | 1.0610× |
| 128 | First to last token | 675.56 | 604.73 | 1.0929× | 4/6 | 1.1425× | 1.0433× | 1.0546× |
| 128 | Server decode | 675.56 | 604.69 | 1.0931× | 4/6 | 1.1428× | 1.0433× | 1.0546× |
| 767 | First token | 17,028.29 | 14,838.80 | 1.1512× | 6/6 | 1.1855× | 1.1263× | 1.1480× |
| 767 | Server prompt | 17,026.80 | 14,837.45 | 1.1512× | 6/6 | 1.1855× | 1.1264× | 1.1481× |
| 767 | Complete request | 17,888.03 | 15,561.47 | 1.1423× | 6/6 | 1.1848× | 1.1151× | 1.1457× |
| 767 | First to last token | 794.10 | 729.07 | 1.1075× | 4/6 | 1.2068× | 0.9100× | 1.0983× |
| 767 | Server decode | 794.11 | 729.32 | 1.1072× | 4/6 | 1.2067× | 0.9098× | 1.0984× |

## Paired results across four runs

Each interval pools the 24 within-pair ratios at that prompt length. Order columns contain 12 pairs each. The pairs span different cache conditions.

| Prompt | Interval | Median ratio | B wins | A first | B first |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | First token | 1.0607× | 15/24 | 1.0667× | 1.0524× |
| 128 | Server prompt | 1.0606× | 15/24 | 1.0667× | 1.0524× |
| 128 | Complete request | 1.0492× | 15/24 | 1.0578× | 1.0328× |
| 128 | First to last token | 0.9152× | 8/24 | 0.9466× | 0.9095× |
| 128 | Server decode | 0.9158× | 8/24 | 0.9467× | 0.9101× |
| 767 | First token | 1.1235× | 22/24 | 1.1164× | 1.1252× |
| 767 | Server prompt | 1.1235× | 22/24 | 1.1165× | 1.1253× |
| 767 | Complete request | 1.1176× | 20/24 | 1.1194× | 1.1176× |
| 767 | First to last token | 0.9593× | 11/24 | 1.0431× | 0.9208× |
| 767 | Server decode | 0.9593× | 11/24 | 1.0430× | 0.9208× |
