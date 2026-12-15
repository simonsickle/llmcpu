# Two workers with opposite launch orders

This check reads the original request clocks from the [main study](../README.md). It pairs rounds 1 and 5, 2 and 6, 3 and 7, and 4 and 8. Each block repeats the same request order with each scheduler launching first once. The ratio divides the sum of the two prior times by the sum of the two rows times. Above one favors rows. A block can favor rows even when one round was slower. The last column counts blocks where rows won both rounds.

Request covers the entire stream. After first subtracts time to the first ID. Aggregates sum those intervals without process setup or gaps between requests. The four blocks reuse all eight pairs. They balance launch position and leave host drift possible.

## [Mapped](../raw/rows257-time-mapped.json)

| Requests | Interval | 1 + 5 | 2 + 6 | 3 + 7 | 4 + 8 | Median | Block wins | Both rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All five | Request | 1.1364× | 1.1365× | 1.0586× | 1.1401× | 1.1365× | 4/4 | 4/4 |
| All five | After first | 1.1722× | 1.2187× | 1.1854× | 1.2041× | 1.1947× | 4/4 | 4/4 |
| Four warm | Request | 1.1359× | 1.1552× | 1.0954× | 1.1238× | 1.1298× | 4/4 | 3/4 |
| Four warm | After first | 1.1672× | 1.2207× | 1.1959× | 1.1787× | 1.1873× | 4/4 | 4/4 |
| cold15x32 | After first | 1.2000× | 1.2074× | 1.1280× | 1.3532× | 1.2037× | 4/4 | 4/4 |
| 15x32 | After first | 1.1799× | 1.2906× | 1.1876× | 1.2097× | 1.1986× | 4/4 | 4/4 |
| 15x64 | After first | 1.2935× | 1.2413× | 1.3046× | 1.1677× | 1.2674× | 4/4 | 4/4 |
| 128x32 | After first | 1.1585× | 1.1616× | 1.1436× | 1.2493× | 1.1600× | 4/4 | 4/4 |
| 509x32 | After first | 1.0382× | 1.1908× | 1.1145× | 1.1297× | 1.1221× | 4/4 | 2/4 |

Timing SHA-256 is `80535cac04753a9d7596b6babfe6e4e4f9efb030e6a47c99184332b88fc7a6cc`.

## [Repack](../raw/rows257-time-repack.json)

| Requests | Interval | 1 + 5 | 2 + 6 | 3 + 7 | 4 + 8 | Median | Block wins | Both rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All five | Request | 1.0593× | 1.1814× | 1.0716× | 1.0186× | 1.0655× | 4/4 | 3/4 |
| All five | After first | 1.0605× | 1.1630× | 1.0683× | 0.9732× | 1.0644× | 3/4 | 3/4 |
| Four warm | Request | 1.0446× | 1.1706× | 1.0874× | 1.0183× | 1.0660× | 4/4 | 1/4 |
| Four warm | After first | 1.0336× | 1.1637× | 1.0811× | 0.9647× | 1.0574× | 3/4 | 3/4 |
| cold15x32 | After first | 1.2295× | 1.1596× | 0.9987× | 1.0163× | 1.0879× | 3/4 | 2/4 |
| 15x32 | After first | 1.1319× | 1.1856× | 1.0402× | 1.0304× | 1.0860× | 4/4 | 2/4 |
| 15x64 | After first | 1.1349× | 1.0471× | 1.1080× | 1.0238× | 1.0776× | 4/4 | 2/4 |
| 128x32 | After first | 0.9206× | 1.3739× | 0.9385× | 1.0062× | 0.9724× | 2/4 | 1/4 |
| 509x32 | After first | 0.9442× | 1.1529× | 1.1792× | 0.8608× | 1.0485× | 2/4 | 2/4 |

Timing SHA-256 is `baa46a27e851ebef7f16cef6a584875893ae2240307d23a90cdc69cb48a134c9`.

Run the [parent audit](../README.md) with both timing reports first. From this directory, run Python 3.11 or later with the commands below.

~~~bash
python3 -BS check.py
python3 -BS test_balanced.py
~~~
