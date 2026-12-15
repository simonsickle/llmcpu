# Granite 1B A400M · ordered three-worker expert rows

All score comparisons and scheduling ratios use matching weight layouts. See the [protocol](README.md) and [native guards](../native/README.md).

| Layout | Fixed scores per checker | Server scores per arm | Upstream replay scores | Matched sampled IDs per arm |
| --- | ---: | ---: | ---: | ---: |
| [mapped](raw/rows55-scores-mapped.json) | 22,414,680 | 7,864,800 | 4,620,570 | 160 |
| [repack](raw/rows55-scores-repack.json) | 22,414,680 | 7,864,800 | 4,620,570 | 160 |

Mapping and repacking can yield different answers. The two disabled controls received the same inputs. The table below compares those controls across layouts. After the first different token, subsequent histories may also differ.

| Prompt × generation | IDs that differ | Score rows that differ |
| --- | ---: | ---: |
| 15x64 | 47 / 64 | 64 / 64 |
| 128x32 | 0 / 32 | 32 / 32 |

## Mapped · [eight pairs](raw/rows55-time-mapped.json)

Times are independently computed medians in milliseconds. Ratios divide prior time by candidate time within each pair. Above one favors the new schedule.

| Request | Interval | Prior ms | Rows ms | Median ratio | Rows wins | Prior first | Rows first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold15x32 | Launch through finish | 681.50 | 671.53 | 1.0622× | 5/8 | 1.0134× | 1.1847× |
| cold15x32 | Request | 526.31 | 514.71 | 1.0782× | 5/8 | 1.0245× | 1.1039× |
| cold15x32 | First token | 103.09 | 105.22 | 0.9844× | 3/8 | 1.0214× | 0.8642× |
| cold15x32 | After first | 411.93 | 415.84 | 1.0803× | 5/8 | 1.0138× | 1.1081× |
| cold15x32 | P95 gap | 16.33 | 18.02 | 0.9616× | 4/8 | 0.9259× | 0.9776× |
| 15x32 | Request | 493.04 | 468.29 | 1.1074× | 5/8 | 1.1074× | 1.0031× |
| 15x32 | First token | 77.19 | 72.23 | 1.1219× | 5/8 | 1.1571× | 1.0972× |
| 15x32 | After first | 413.90 | 389.02 | 1.0992× | 5/8 | 1.0992× | 1.0871× |
| 15x32 | P95 gap | 17.36 | 18.70 | 1.0030× | 4/8 | 0.9199× | 1.0492× |
| 15x64 | Request | 984.56 | 882.98 | 1.0803× | 5/8 | 1.0114× | 1.0803× |
| 15x64 | First token | 75.35 | 68.14 | 1.0738× | 6/8 | 1.0681× | 1.0800× |
| 15x64 | After first | 906.80 | 807.33 | 1.0881× | 5/8 | 1.0096× | 1.0881× |
| 15x64 | P95 gap | 18.74 | 17.66 | 1.1534× | 6/8 | 1.0171× | 1.1534× |
| 128x32 | Request | 790.44 | 708.68 | 1.1005× | 5/8 | 1.0535× | 1.1005× |
| 128x32 | First token | 305.70 | 314.78 | 1.0243× | 4/8 | 0.9029× | 1.0890× |
| 128x32 | After first | 469.05 | 390.09 | 1.1978× | 8/8 | 1.2075× | 1.1623× |
| 128x32 | P95 gap | 20.42 | 16.13 | 1.2657× | 6/8 | 1.4128× | 1.1470× |

## Repack · [eight pairs](raw/rows55-time-repack.json)

Times are independently computed medians in milliseconds. Ratios divide prior time by candidate time within each pair. Above one favors the new schedule.

| Request | Interval | Prior ms | Rows ms | Median ratio | Rows wins | Prior first | Rows first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold15x32 | Launch through finish | 818.30 | 804.28 | 1.0708× | 4/8 | 1.2149× | 1.0283× |
| cold15x32 | Request | 465.77 | 430.13 | 1.0344× | 5/8 | 1.0344× | 1.1043× |
| cold15x32 | First token | 50.83 | 53.87 | 0.9673× | 3/8 | 0.9196× | 1.0461× |
| cold15x32 | After first | 414.94 | 371.52 | 1.0593× | 5/8 | 1.0593× | 1.1129× |
| cold15x32 | P95 gap | 18.52 | 17.13 | 1.0906× | 4/8 | 1.1193× | 1.0198× |
| 15x32 | Request | 432.64 | 424.28 | 1.0407× | 5/8 | 0.9985× | 1.0751× |
| 15x32 | First token | 53.75 | 45.94 | 1.1423× | 5/8 | 0.9806× | 1.2057× |
| 15x32 | After first | 378.74 | 376.87 | 1.0467× | 4/8 | 1.0039× | 1.0467× |
| 15x32 | P95 gap | 17.16 | 15.96 | 1.0508× | 4/8 | 1.0940× | 1.0508× |
| 15x64 | Request | 842.70 | 805.32 | 1.0398× | 6/8 | 1.0381× | 1.0543× |
| 15x64 | First token | 56.08 | 54.93 | 1.0918× | 5/8 | 1.1101× | 1.0918× |
| 15x64 | After first | 790.59 | 760.91 | 1.0589× | 6/8 | 1.0433× | 1.0589× |
| 15x64 | P95 gap | 16.79 | 16.23 | 1.0431× | 5/8 | 0.9989× | 1.0431× |
| 128x32 | Request | 696.76 | 714.26 | 1.0565× | 5/8 | 1.0715× | 1.0047× |
| 128x32 | First token | 274.87 | 270.17 | 1.0190× | 4/8 | 0.9811× | 1.0692× |
| 128x32 | After first | 432.92 | 413.03 | 1.0267× | 5/8 | 1.0562× | 0.9283× |
| 128x32 | P95 gap | 18.48 | 17.47 | 1.0144× | 4/8 | 1.1528× | 0.8990× |
