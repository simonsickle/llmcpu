# Granite 1B A400M · two-worker expert rows

All score comparisons and scheduling ratios use matching weight layouts. See the [protocol](README.md) and [native guards](../native/README.md).

| Layout | Fixed scores per checker | Server scores per arm | Upstream replay scores | Matched sampled IDs per arm |
| --- | ---: | ---: | ---: | ---: |
| [mapped](raw/rows257-scores-mapped.json) | 22,414,680 | 9,437,760 | 6,144,375 | 192 |
| [repack](raw/rows257-scores-repack.json) | 22,414,680 | 9,437,760 | 6,144,375 | 192 |

Mapping and repacking can yield different answers. The two disabled controls received the same inputs. The table below compares those controls across layouts. After the first different token, subsequent histories may also differ.

| Prompt × generation | IDs that differ | Score rows that differ |
| --- | ---: | ---: |
| 15x64 | 47 / 64 | 64 / 64 |
| 128x32 | 0 / 32 | 32 / 32 |
| 509x32 | 0 / 32 | 32 / 32 |

## Mapped · [eight pairs](raw/rows257-time-mapped.json)

Times are independently computed medians in milliseconds. Ratios divide prior time by candidate time within each pair. Above one favors the new schedule.

| Request | Interval | Prior ms | Rows ms | Median ratio | Rows wins | Prior first | Rows first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold15x32 | Launch through finish | 907.03 | 780.83 | 1.1533× | 5/8 | 1.1539× | 1.0657× |
| cold15x32 | Request | 675.99 | 639.03 | 1.0095× | 4/8 | 1.0095× | 1.0585× |
| cold15x32 | First token | 132.60 | 147.52 | 0.8592× | 1/8 | 0.8592× | 0.7249× |
| cold15x32 | After first | 550.29 | 477.56 | 1.1322× | 8/8 | 1.1295× | 1.2248× |
| cold15x32 | P95 gap | 20.90 | 17.62 | 1.0808× | 7/8 | 1.0808× | 1.1907× |
| 15x32 | Request | 661.15 | 544.48 | 1.1957× | 8/8 | 1.1170× | 1.3481× |
| 15x32 | First token | 97.07 | 83.91 | 1.0498× | 4/8 | 0.9456× | 1.3706× |
| 15x32 | After first | 557.98 | 462.12 | 1.1828× | 8/8 | 1.1633× | 1.2057× |
| 15x32 | P95 gap | 20.51 | 17.74 | 1.1609× | 8/8 | 1.1609× | 1.1542× |
| 15x64 | Request | 1286.03 | 1040.40 | 1.1952× | 8/8 | 1.1814× | 1.2865× |
| 15x64 | First token | 110.21 | 110.40 | 1.0237× | 4/8 | 1.0745× | 1.0237× |
| 15x64 | After first | 1168.04 | 928.35 | 1.2026× | 8/8 | 1.1930× | 1.3341× |
| 15x64 | P95 gap | 21.43 | 17.41 | 1.1960× | 8/8 | 1.1799× | 1.3008× |
| 128x32 | Request | 982.36 | 892.75 | 1.1074× | 6/8 | 1.1328× | 1.0159× |
| 128x32 | First token | 364.63 | 380.99 | 1.0016× | 4/8 | 1.0437× | 0.7811× |
| 128x32 | After first | 619.39 | 529.67 | 1.2021× | 8/8 | 1.2021× | 1.2094× |
| 128x32 | P95 gap | 22.75 | 20.17 | 1.2082× | 8/8 | 1.1835× | 1.2710× |
| 509x32 | Request | 2524.74 | 2353.08 | 1.0476× | 5/8 | 0.9853× | 1.1427× |
| 509x32 | First token | 1555.06 | 1493.14 | 1.0801× | 5/8 | 0.9480× | 1.1628× |
| 509x32 | After first | 926.61 | 794.50 | 1.1016× | 6/8 | 0.9949× | 1.1834× |
| 509x32 | P95 gap | 34.02 | 30.90 | 1.0892× | 6/8 | 0.9477× | 1.1396× |
| All requests | Request | 6296.39 | 5473.03 | 1.0862× | 8/8 | 1.0678× | 1.2086× |
| All requests | After first | 3903.38 | 3196.05 | 1.1992× | 8/8 | 1.1245× | 1.2336× |
| Four warm requests | Request | 5542.65 | 4883.56 | 1.1038× | 7/8 | 1.0757× | 1.1837× |
| Four warm requests | After first | 3283.53 | 2721.74 | 1.1782× | 8/8 | 1.1295× | 1.2299× |

Each aggregate sums the indicated request intervals per launch, then compares matching launches. It excludes setup and time between requests.

### Warm request positions

Each position contains two rounds with opposite launch orders. The first two columns per interval give one prior/rows ratio each. The last column gives strict wins. [All samples and metrics](positions.csv).

| Request | Position | Request, prior first | Rows first | Wins | After first, prior first | Rows first | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15x32 | 1 | 1.1150× | 1.4693× | 2/2 | 1.1788× | 1.1808× | 2/2 |
| 15x32 | 2 | 1.1873× | 1.2042× | 2/2 | 1.2331× | 1.1848× | 2/2 |
| 15x32 | 3 | 1.0963× | 1.4391× | 2/2 | 1.1246× | 1.5061× | 2/2 |
| 15x32 | 4 | 1.1189× | 1.2570× | 2/2 | 1.1478× | 1.2265× | 2/2 |
| 15x64 | 1 | 1.1573× | 1.2425× | 2/2 | 1.1879× | 1.2923× | 2/2 |
| 15x64 | 2 | 1.2088× | 1.3305× | 2/2 | 1.1981× | 1.3759× | 2/2 |
| 15x64 | 3 | 1.1811× | 1.4064× | 2/2 | 1.1810× | 1.4386× | 2/2 |
| 15x64 | 4 | 1.1817× | 1.1203× | 2/2 | 1.2070× | 1.1265× | 2/2 |
| 128x32 | 1 | 1.1382× | 0.9097× | 1/2 | 1.2443× | 1.0533× | 2/2 |
| 128x32 | 2 | 1.0446× | 1.0874× | 2/2 | 1.0252× | 1.3405× | 2/2 |
| 128x32 | 3 | 1.1273× | 1.3917× | 2/2 | 1.2215× | 1.2797× | 2/2 |
| 128x32 | 4 | 1.1431× | 0.9443× | 1/2 | 1.1826× | 1.1391× | 2/2 |
| 509x32 | 1 | 0.9647× | 1.1460× | 1/2 | 1.1237× | 1.1366× | 2/2 |
| 509x32 | 2 | 1.0894× | 0.9770× | 1/2 | 1.0020× | 1.2303× | 2/2 |
| 509x32 | 3 | 1.0059× | 1.1394× | 2/2 | 0.9877× | 1.0795× | 1/2 |
| 509x32 | 4 | 0.8676× | 1.5329× | 1/2 | 0.9026× | 1.5561× | 1/2 |

## Repack · [eight pairs](raw/rows257-time-repack.json)

Times are independently computed medians in milliseconds. Ratios divide prior time by candidate time within each pair. Above one favors the new schedule.

| Request | Interval | Prior ms | Rows ms | Median ratio | Rows wins | Prior first | Rows first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold15x32 | Launch through finish | 1052.99 | 900.41 | 1.1691× | 5/8 | 1.1842× | 1.1069× |
| cold15x32 | Request | 554.60 | 501.50 | 1.0852× | 6/8 | 1.1411× | 0.9962× |
| cold15x32 | First token | 75.57 | 78.30 | 1.0502× | 5/8 | 1.0853× | 0.9718× |
| cold15x32 | After first | 472.43 | 421.02 | 1.0717× | 6/8 | 1.1524× | 0.9961× |
| cold15x32 | P95 gap | 20.62 | 16.65 | 1.1072× | 7/8 | 1.3028× | 1.0718× |
| 15x32 | Request | 534.43 | 484.35 | 1.1164× | 7/8 | 1.1225× | 1.0733× |
| 15x32 | First token | 79.88 | 64.68 | 1.2814× | 7/8 | 1.3725× | 1.1544× |
| 15x32 | After first | 449.99 | 416.17 | 1.1054× | 6/8 | 1.1054× | 1.0629× |
| 15x32 | P95 gap | 16.55 | 15.10 | 1.1414× | 7/8 | 1.0962× | 1.1974× |
| 15x64 | Request | 988.68 | 905.12 | 1.0858× | 6/8 | 1.0638× | 1.0858× |
| 15x64 | First token | 64.52 | 57.88 | 1.0827× | 6/8 | 1.1766× | 1.0311× |
| 15x64 | After first | 922.27 | 845.61 | 1.0995× | 6/8 | 1.0598× | 1.0995× |
| 15x64 | P95 gap | 16.51 | 15.61 | 1.0653× | 5/8 | 1.0653× | 1.0336× |
| 128x32 | Request | 829.16 | 798.51 | 0.9928× | 4/8 | 0.9915× | 1.0334× |
| 128x32 | First token | 320.29 | 309.84 | 1.0699× | 5/8 | 1.0189× | 1.0699× |
| 128x32 | After first | 479.68 | 476.07 | 0.9666× | 3/8 | 0.9575× | 1.0143× |
| 128x32 | P95 gap | 18.08 | 18.94 | 0.8882× | 3/8 | 0.9969× | 0.8771× |
| 509x32 | Request | 2181.88 | 2039.47 | 1.0731× | 6/8 | 1.2208× | 1.0034× |
| 509x32 | First token | 1442.28 | 1262.48 | 1.1726× | 6/8 | 1.2815× | 1.0330× |
| 509x32 | After first | 809.35 | 761.61 | 1.0303× | 4/8 | 1.1126× | 0.9954× |
| 509x32 | P95 gap | 31.15 | 29.87 | 1.0300× | 4/8 | 1.1219× | 1.0098× |
| All requests | Request | 5089.84 | 4834.57 | 1.0715× | 7/8 | 1.1497× | 1.0164× |
| All requests | After first | 3129.20 | 2947.36 | 1.0602× | 7/8 | 1.0878× | 1.0393× |
| Four warm requests | Request | 4540.12 | 4320.41 | 1.0792× | 5/8 | 1.1320× | 1.0124× |
| Four warm requests | After first | 2653.30 | 2488.09 | 1.0337× | 6/8 | 1.0661× | 1.0215× |

Each aggregate sums the indicated request intervals per launch, then compares matching launches. It excludes setup and time between requests.

### Warm request positions

Each position contains two rounds with opposite launch orders. The first two columns per interval give one prior/rows ratio each. The last column gives strict wins. [All samples and metrics](positions.csv).

| Request | Position | Request, prior first | Rows first | Wins | After first, prior first | Rows first | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15x32 | 1 | 1.1082× | 1.1247× | 2/2 | 1.1260× | 1.1374× | 2/2 |
| 15x32 | 2 | 1.1054× | 1.0220× | 2/2 | 1.0774× | 0.9864× | 1/2 |
| 15x32 | 3 | 1.1555× | 1.2992× | 2/2 | 1.1178× | 1.2685× | 2/2 |
| 15x32 | 4 | 1.1367× | 0.9710× | 1/2 | 1.0931× | 0.9884× | 1/2 |
| 15x64 | 1 | 0.9785× | 1.1255× | 1/2 | 0.9614× | 1.1365× | 1/2 |
| 15x64 | 2 | 1.1491× | 1.1231× | 2/2 | 1.1471× | 1.1238× | 2/2 |
| 15x64 | 3 | 1.2043× | 1.0180× | 2/2 | 1.2060× | 1.0158× | 2/2 |
| 15x64 | 4 | 0.9729× | 1.0485× | 1/2 | 0.9725× | 1.0753× | 1/2 |
| 128x32 | 1 | 1.0909× | 0.9596× | 1/2 | 0.9682× | 0.9131× | 0/2 |
| 128x32 | 2 | 1.0181× | 1.4529× | 2/2 | 1.0985× | 1.6598× | 2/2 |
| 128x32 | 3 | 0.8831× | 1.0993× | 1/2 | 0.9469× | 1.0635× | 1/2 |
| 128x32 | 4 | 0.9648× | 0.9675× | 0/2 | 0.8812× | 0.9651× | 0/2 |
| 509x32 | 1 | 1.0251× | 1.0211× | 2/2 | 0.9411× | 0.7988× | 0/2 |
| 509x32 | 2 | 1.2675× | 0.9857× | 1/2 | 1.2651× | 1.1005× | 2/2 |
| 509x32 | 3 | 1.1741× | 0.9015× | 1/2 | 0.9816× | 0.9117× | 0/2 |
| 509x32 | 4 | 1.2835× | 1.1211× | 2/2 | 1.2437× | 1.0791× | 2/2 |
