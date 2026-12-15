# Granite 1B A400M · four-worker expert rows

All score comparisons and scheduling ratios use matching weight layouts. See the [protocol](README.md) and [native guards](../native/README.md).

| Layout | Fixed scores per checker | Server scores per arm | Upstream replay scores | Matched sampled IDs per arm |
| --- | ---: | ---: | ---: | ---: |
| [mapped](raw/rows456-v2-scores-mapped.json) | 22,414,680 | 9,437,760 | 6,144,375 | 192 |
| [repack](raw/rows456-v2-scores-repack.json) | 22,414,680 | 9,437,760 | 6,144,375 | 192 |

Mapping and repacking can yield different answers. The two disabled controls received the same inputs. The table below compares those controls across layouts. After the first different token, subsequent histories may also differ.

| Prompt × generation | IDs that differ | Score rows that differ |
| --- | ---: | ---: |
| 15x64 | 47 / 64 | 64 / 64 |
| 128x32 | 0 / 32 | 32 / 32 |
| 509x32 | 0 / 32 | 32 / 32 |

## Mapped · [eight pairs](raw/rows456-v2-time-mapped.json)

Times are independently computed medians in milliseconds. Ratios divide prior time by candidate time within each pair. Above one favors the new schedule.

| Request | Interval | Prior ms | Rows ms | Median ratio | Rows wins | Prior first | Rows first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold15x32 | Launch through finish | 631.74 | 609.09 | 1.0952× | 6/8 | 1.1515× | 0.9252× |
| cold15x32 | Request | 456.74 | 421.71 | 1.0522× | 5/8 | 1.1513× | 0.9208× |
| cold15x32 | First token | 84.77 | 90.73 | 0.9020× | 3/8 | 0.9440× | 0.8268× |
| cold15x32 | After first | 370.90 | 322.63 | 1.0971× | 6/8 | 1.2225× | 1.0376× |
| cold15x32 | P95 gap | 16.28 | 14.48 | 0.9661× | 3/8 | 1.1893× | 0.7843× |
| 15x32 | Request | 429.10 | 415.09 | 1.1200× | 6/8 | 1.0487× | 1.1880× |
| 15x32 | First token | 61.85 | 60.49 | 1.0534× | 5/8 | 0.9967× | 1.0956× |
| 15x32 | After first | 369.75 | 354.61 | 1.1321× | 6/8 | 1.0575× | 1.2007× |
| 15x32 | P95 gap | 18.75 | 15.57 | 1.1723× | 5/8 | 0.9591× | 1.4009× |
| 15x64 | Request | 863.55 | 780.46 | 1.1028× | 6/8 | 1.0286× | 1.2846× |
| 15x64 | First token | 61.00 | 64.93 | 0.9754× | 4/8 | 0.8814× | 1.0998× |
| 15x64 | After first | 801.16 | 715.53 | 1.1174× | 6/8 | 1.0226× | 1.2932× |
| 15x64 | P95 gap | 17.93 | 17.87 | 1.1095× | 5/8 | 0.7954× | 1.4127× |
| 128x32 | Request | 680.39 | 638.78 | 1.0152× | 4/8 | 0.8898× | 1.0852× |
| 128x32 | First token | 251.20 | 237.29 | 0.8921× | 3/8 | 0.8846× | 1.0856× |
| 128x32 | After first | 433.38 | 394.63 | 1.0441× | 5/8 | 0.9026× | 1.1037× |
| 128x32 | P95 gap | 20.13 | 17.60 | 0.9811× | 4/8 | 0.9811× | 1.0336× |
| 509x32 | Request | 1681.04 | 1565.09 | 1.0960× | 6/8 | 1.0138× | 1.1222× |
| 509x32 | First token | 996.29 | 932.21 | 1.0791× | 6/8 | 1.0140× | 1.0988× |
| 509x32 | After first | 595.81 | 561.62 | 1.0725× | 6/8 | 1.0142× | 1.1178× |
| 509x32 | P95 gap | 26.37 | 30.28 | 0.8824× | 1/8 | 0.7610× | 0.9303× |
| All requests | Request | 4072.37 | 3811.02 | 1.0734× | 6/8 | 1.0049× | 1.1064× |
| All requests | After first | 2592.15 | 2440.35 | 1.0785× | 7/8 | 1.0325× | 1.1324× |
| Four warm requests | Request | 3651.18 | 3371.37 | 1.0824× | 6/8 | 0.9976× | 1.1430× |
| Four warm requests | After first | 2229.85 | 2097.31 | 1.0944× | 6/8 | 1.0000× | 1.1579× |

Each aggregate sums the indicated request intervals per launch, then compares matching launches. It excludes setup and time between requests.

## Repack · [eight pairs](raw/rows456-v2-time-repack.json)

Times are independently computed medians in milliseconds. Ratios divide prior time by candidate time within each pair. Above one favors the new schedule.

| Request | Interval | Prior ms | Rows ms | Median ratio | Rows wins | Prior first | Rows first |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold15x32 | Launch through finish | 740.19 | 775.25 | 0.9982× | 4/8 | 1.0090× | 0.8420× |
| cold15x32 | Request | 407.32 | 383.32 | 1.0222× | 5/8 | 1.0476× | 1.0045× |
| cold15x32 | First token | 48.01 | 48.01 | 1.0058× | 4/8 | 1.0490× | 0.9914× |
| cold15x32 | After first | 353.37 | 335.45 | 1.0259× | 5/8 | 1.0557× | 1.0068× |
| cold15x32 | P95 gap | 16.01 | 15.06 | 0.9966× | 4/8 | 1.0372× | 0.9924× |
| 15x32 | Request | 426.86 | 392.94 | 1.0430× | 6/8 | 1.1313× | 1.0070× |
| 15x32 | First token | 50.76 | 47.60 | 1.0363× | 6/8 | 1.0888× | 1.0363× |
| 15x32 | After first | 373.62 | 341.49 | 1.0487× | 7/8 | 1.1308× | 1.0169× |
| 15x32 | P95 gap | 16.85 | 17.11 | 0.9824× | 3/8 | 1.1270× | 0.9824× |
| 15x64 | Request | 911.99 | 768.55 | 1.1148× | 6/8 | 0.9969× | 1.1596× |
| 15x64 | First token | 46.49 | 50.37 | 0.9870× | 4/8 | 1.0149× | 0.9396× |
| 15x64 | After first | 865.60 | 720.11 | 1.1266× | 6/8 | 0.9817× | 1.1765× |
| 15x64 | P95 gap | 21.03 | 15.19 | 1.1447× | 5/8 | 0.9552× | 1.4268× |
| 128x32 | Request | 724.04 | 679.37 | 0.9392× | 4/8 | 0.9434× | 0.9262× |
| 128x32 | First token | 243.71 | 236.19 | 0.9649× | 4/8 | 0.9112× | 1.0626× |
| 128x32 | After first | 422.73 | 397.47 | 1.0196× | 5/8 | 1.0544× | 0.9275× |
| 128x32 | P95 gap | 19.82 | 17.45 | 1.0410× | 5/8 | 1.1288× | 0.8422× |
| 509x32 | Request | 1535.69 | 1510.48 | 1.0356× | 5/8 | 1.0731× | 0.9903× |
| 509x32 | First token | 948.04 | 947.69 | 1.0628× | 6/8 | 1.0863× | 1.0077× |
| 509x32 | After first | 607.48 | 582.34 | 1.0174× | 4/8 | 1.0156× | 1.0348× |
| 509x32 | P95 gap | 23.75 | 23.38 | 0.9653× | 3/8 | 0.9653× | 0.9163× |
| All requests | Request | 4040.65 | 3962.36 | 1.0312× | 5/8 | 1.0544× | 1.0077× |
| All requests | After first | 2627.93 | 2583.67 | 1.0123× | 5/8 | 1.0266× | 1.0014× |
| Four warm requests | Request | 3639.57 | 3526.14 | 1.0350× | 5/8 | 1.0551× | 1.0108× |
| Four warm requests | After first | 2269.15 | 2217.00 | 1.0312× | 5/8 | 1.0158× | 1.0495× |

Each aggregate sums the indicated request intervals per launch, then compares matching launches. It excludes setup and time between requests.
