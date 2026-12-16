# GPT-OSS 20B prompt timing with file-cache observations

[Method](README.md) · [Pilot](../summary.md) · [Statistics](captures.json) · [Raw observations](raw/resident.json.gz) · [Log](raw/resident.log.gz)

**The run did not meet the full residency criterion. All pairs are included.** The loader saw 2,956,438 of 2,956,438 pages after hashing. The initial memory budget was 12,494.7 MiB against a requirement of 12,124.6 MiB. Shared memory ranged from 3,769.3 to 3,769.3 MiB under a cgroup limit of 16,384.0 MiB. The servers recorded 208 major faults and 132,919,296 bytes of storage reads between the first and last sample. The entire cgroup recorded 177 major faults. Snapshots cannot establish what stayed in memory between them.

A uses the standard mapped path. B enables the three-row AVX-512 VNNI kernel. B first reported it at 128 prompt tokens. Inputs, generated IDs and text matched the pilot by digest. Each setting evaluated 6,281 input tokens and generated 120 tokens across 15 requests, including warm-up. No prompt tokens were reused.

| Requests | All pages present | Most missing pages | Active major faults | Active reads, bytes |
| --- | ---: | ---: | ---: | ---: |
| Warm-up | 11/12 | 5,770 | 180 | 125,337,600 |
| 128 A | 0/12 | 7,166 | 10 | 2,699,264 |
| 128 B | 0/12 | 7,166 | 0 | 0 |
| 767 A | 0/12 | 12,933 | 10 | 2,695,168 |
| 767 B | 0/12 | 12,933 | 8 | 2,187,264 |

## Prompt processing in each run

Rates divide prompt length by median server prompt time. Each ratio compares A with B within the same run. The pilot had no page samples. Changes between runs cannot be attributed to file residency alone.

| Prompt | Run | A tokens/s | B tokens/s | Paired A/B | B wins | A first | B first |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Pilot | 19.69 | 20.42 | 1.0911× | 3/6 | 0.9591× | 1.2434× |
| 128 | Follow-up | 48.30 | 46.24 | 0.9254× | 2/6 | 0.8382× | 0.9911× |
| 767 | Pilot | 26.82 | 29.63 | 1.1474× | 5/6 | 1.2230× | 1.0327× |
| 767 | Follow-up | 46.05 | 50.71 | 1.1085× | 6/6 | 1.0799× | 1.1241× |

## Follow-up intervals

Times are medians in milliseconds. Paired A/B is the median of six time ratios. Values above one favor B. Overall divides the sums of all six times per setting.

| Prompt | Interval | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | First token | 2,651.43 | 2,771.54 | 0.9247× | 2/6 | 0.8381× | 0.9912× | 0.9624× |
| 128 | Server prompt | 2,650.13 | 2,767.91 | 0.9254× | 2/6 | 0.8382× | 0.9911× | 0.9627× |
| 128 | Complete request | 3,217.18 | 3,463.64 | 0.9157× | 2/6 | 0.8629× | 0.9684× | 0.9511× |
| 128 | First to last token | 626.90 | 679.94 | 0.8724× | 1/6 | 0.9746× | 0.8678× | 0.9063× |
| 128 | Server decode | 626.98 | 679.94 | 0.8724× | 1/6 | 0.9748× | 0.8678× | 0.9062× |
| 767 | First token | 16,657.24 | 15,127.07 | 1.1085× | 6/6 | 1.0799× | 1.1241× | 1.1099× |
| 767 | Server prompt | 16,655.83 | 15,125.39 | 1.1085× | 6/6 | 1.0799× | 1.1241× | 1.1100× |
| 767 | Complete request | 17,442.44 | 15,816.57 | 1.1007× | 6/6 | 1.0732× | 1.1200× | 1.1020× |
| 767 | First to last token | 757.00 | 794.84 | 0.9402× | 2/6 | 0.9485× | 0.8627× | 0.9512× |
| 767 | Server decode | 757.01 | 794.81 | 0.9403× | 2/6 | 0.9486× | 0.8627× | 0.9511× |
