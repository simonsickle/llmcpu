# GPT-OSS 20B prompt timing with file-cache observations

[Method](README.md) · [Pilot](../../summary.md) · [First repeat](../summary.md) · [Statistics](captures.json) · [Raw observations](raw/resident.json.gz) · [Log](raw/resident.log.gz)

**The run did not meet the full residency criterion. All pairs are included.** The loader saw 2,956,438 of 2,956,438 pages after hashing. The initial memory budget was 12,679.6 MiB against a requirement of 12,124.6 MiB. Shared memory ranged from 3,584.6 to 3,584.7 MiB under a cgroup limit of 16,384.0 MiB. The servers recorded 37 major faults and 32,768 bytes of storage reads between the first and last sample. The entire cgroup recorded 8 major faults. Snapshots cannot establish what stayed in memory between them.

A uses the standard mapped path. B enables the three-row AVX-512 VNNI kernel. B first reported it at 128 prompt tokens. Inputs, generated IDs and text matched the pilot by digest. Each setting evaluated 6,281 input tokens and generated 120 tokens across 15 requests, including warm-up. No prompt tokens were reused.

| Requests | All pages present | Most missing pages | Active major faults | Active reads, bytes |
| --- | ---: | ---: | ---: | ---: |
| Warm-up | 12/12 | 0 | 29 | 0 |
| 128 A | 12/12 | 0 | 0 | 0 |
| 128 B | 12/12 | 0 | 0 | 0 |
| 767 A | 2/12 | 5,320 | 4 | 16,384 |
| 767 B | 3/12 | 5,317 | 4 | 16,384 |

## Prompt processing in each run

Rates divide prompt length by median server prompt time. Each ratio compares A with B within the same run. The pilot had no page samples. Changes between runs cannot be attributed to file residency alone.

| Prompt | Run | A tokens/s | B tokens/s | Paired A/B | B wins | A first | B first |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Pilot | 19.69 | 20.42 | 1.0911× | 3/6 | 0.9591× | 1.2434× |
| 128 | First repeat | 48.30 | 46.24 | 0.9254× | 2/6 | 0.8382× | 0.9911× |
| 128 | Second repeat | 40.28 | 42.09 | 1.0963× | 5/6 | 1.0838× | 1.1088× |
| 767 | Pilot | 26.82 | 29.63 | 1.1474× | 5/6 | 1.2230× | 1.0327× |
| 767 | First repeat | 46.05 | 50.71 | 1.1085× | 6/6 | 1.0799× | 1.1241× |
| 767 | Second repeat | 42.71 | 47.87 | 1.0800× | 5/6 | 1.0114× | 1.1486× |

## Second repeat intervals

Times are medians in milliseconds. Paired A/B is the median of six time ratios. Values above one favor B. Overall divides the sums of all six times per setting.

| Prompt | Interval | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | First token | 3,179.18 | 3,042.16 | 1.0963× | 5/6 | 1.0838× | 1.1088× | 1.0718× |
| 128 | Server prompt | 3,177.95 | 3,040.92 | 1.0963× | 5/6 | 1.0838× | 1.1088× | 1.0719× |
| 128 | Complete request | 3,841.27 | 3,827.88 | 1.0605× | 4/6 | 1.0454× | 1.0757× | 1.0362× |
| 128 | First to last token | 671.75 | 785.51 | 0.9091× | 1/6 | 0.8996× | 0.9450× | 0.8967× |
| 128 | Server decode | 671.74 | 785.56 | 0.9090× | 1/6 | 0.8995× | 0.9451× | 0.8967× |
| 767 | First token | 17,958.50 | 16,023.15 | 1.0800× | 5/6 | 1.0114× | 1.1487× | 1.1015× |
| 767 | Server prompt | 17,956.35 | 16,021.23 | 1.0800× | 5/6 | 1.0114× | 1.1486× | 1.1015× |
| 767 | Complete request | 18,785.46 | 16,836.15 | 1.0714× | 3/6 | 0.9960× | 1.1467× | 1.0948× |
| 767 | First to last token | 734.38 | 771.48 | 0.9426× | 2/6 | 0.9152× | 1.1009× | 0.9585× |
| 767 | Server decode | 734.32 | 771.81 | 0.9427× | 2/6 | 0.9154× | 1.1010× | 0.9584× |
