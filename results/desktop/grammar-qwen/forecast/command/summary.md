# Qwen JSON lists from a fresh command

[Method](README.md) · [Statistics](captures.json) · [Launcher change](release.patch.gz) · [Source and binary hashes](launch.sha256)

A uses the existing 15-token schema setting. B requests an early list proposal and up to 63 verified guesses. Each command must return the same 24 names, in order, one name per line.

## qwen3-0.6b · check

[Report](raw/schema112-q3-check.json.gz) · [Log](raw/schema112-q3-check.log.gz)

Each diagnostic request used 106 input IDs and produced 121 output IDs. All 18,384,256 committed vocabulary scores per setting matched direct decoding. B accepted 113 of 113 proposals. Its widest verification batch included 64 positions.

## qwen3-0.6b · time

[Report](raw/schema112-q3-time.json.gz) · [Log](raw/schema112-q3-time.log.gz)

Times are medians in milliseconds. Ratios divide A by B within pairs. A ratio above one favors B. The order columns split the pairs by which command ran first. The final column divides total A time by total B time.

| Interval | A ms | B ms | Paired median | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Launch to first answer byte | 862.34 | 1,000.13 | 1.0335× | 2/4 | 0.8801× | 1.1549× | 0.9858× |
| Launch to exit | 2,196.66 | 2,153.93 | 1.1037× | 3/4 | 0.9834× | 1.1602× | 1.0618× |
| Request to first visible text | 364.65 | 430.61 | 0.8810× | 1/4 | 0.8102× | 1.0167× | 0.8948× |
| Whole request | 1,563.27 | 1,413.33 | 1.0844× | 3/4 | 1.0031× | 1.2459× | 1.1084× |
| Longest gap between chunks | 216.96 | 449.51 | 0.5275× | 0/4 | 0.3208× | 0.7110× | 0.5195× |

## qwen2.5-1.5b · check

[Report](raw/schema112-q2-check.json.gz) · [Log](raw/schema112-q2-check.log.gz)

Each diagnostic request used 123 input IDs and produced 125 output IDs. All 18,992,000 committed vocabulary scores per setting matched direct decoding. B accepted 114 of 119 proposals. Its widest verification batch included 64 positions.

## qwen2.5-1.5b · time

[Report](raw/schema112-q2-time.json.gz) · [Log](raw/schema112-q2-time.log.gz)

Times are medians in milliseconds. Ratios divide A by B within pairs. A ratio above one favors B. The order columns split the pairs by which command ran first. The final column divides total A time by total B time.

| Interval | A ms | B ms | Paired median | B wins | A first | B first | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Launch to first answer byte | 1,175.73 | 1,100.15 | 1.0927× | 3/4 | 1.2537× | 0.8694× | 1.0338× |
| Launch to exit | 3,394.61 | 3,057.61 | 1.0973× | 3/4 | 1.0973× | 1.0702× | 1.0716× |
| Request to first visible text | 786.81 | 761.22 | 1.0783× | 2/4 | 1.0817× | 0.9046× | 0.9439× |
| Whole request | 2,915.58 | 2,665.02 | 1.0310× | 2/4 | 1.0310× | 1.1023× | 1.0465× |
| Longest gap between chunks | 308.66 | 745.71 | 0.3753× | 0/4 | 0.4146× | 0.3427× | 0.3706× |
