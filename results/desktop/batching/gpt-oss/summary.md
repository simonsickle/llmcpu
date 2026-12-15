# GPT-OSS 20B CPU queue results

The [protocol](README.md) explains the controls and limits. Same prefix counts score mismatches through the first differing output ID, inclusive. Logical weight estimates count each distinct matrix once per graph. They do not measure memory traffic or elapsed time.

## quick · 4 slots · short prompts · scores

[Report](raw/oss50-quick.json) · [Console](raw/oss50-quick.log)

Each arm delivered 76 IDs. Each score row contained 201,088 FP32 values, for 15,282,688 values per arm.

| Arm | Calls | Live refills | Changed IDs | Changed score rows | Same prefix | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| solo | 76 | 0 | 0 | 0 | 0 | 10955.0 |
| exact | 34 | 4 | 0 | 0 | 0 | 10996.1 |

Ordered generation grouped 61 of 68 decode positions into 19 calls (3 of width 2, 9 of width 3, 7 of width 4). The grouped calls covered 456 layer checks. Across these calls, 3,954 of 17,568 expert projection uses shared a matrix with another column. Estimated logical weight bytes fell by 41.2% across all decode positions.

## swa · 4 slots · swa prompts · scores

[Report](raw/oss50-swa.json) · [Console](raw/oss50-swa.log)

Each arm delivered 76 IDs. Each score row contained 201,088 FP32 values, for 15,282,688 values per arm.

| Arm | Calls | Live refills | Changed IDs | Changed score rows | Same prefix | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| solo | 76 | 0 | 0 | 0 | 0 | 11068.4 |
| exact | 35 | 4 | 0 | 0 | 0 | 11108.7 |

Ordered generation grouped 62 of 68 decode positions into 21 calls (7 of width 2, 8 of width 3, 6 of width 4). The grouped calls covered 504 layer checks. Across these calls, 3,705 of 17,856 expert projection uses shared a matrix with another column. Estimated logical weight bytes fell by 39.9% across all decode positions.

25 grouped positions were below 128 and 37 were at or above it.

## short · 4 slots · short prompts · scores

[Report](raw/oss50-short.json) · [Console](raw/oss50-short.log)

Each arm delivered 76 IDs. Each score row contained 201,088 FP32 values, for 15,282,688 values per arm.

| Arm | Calls | Live refills | Changed IDs | Changed score rows | Same prefix | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| solo | 76 | 0 | 0 | 0 | 0 | 10955.8 |
| native | 24 | 4 | 0 | 60 | 60 | 10996.2 |
| serial | 76 | 4 | 0 | 0 | 0 | 10994.3 |
| exact | 36 | 4 | 0 | 0 | 0 | 10996.3 |

Ordered generation grouped 57 of 68 decode positions into 17 calls (2 of width 2, 7 of width 3, 8 of width 4). The grouped calls covered 408 layer checks. Across these calls, 3,480 of 16,416 expert projection uses shared a matrix with another column. Estimated logical weight bytes fell by 38.6% across all decode positions.

## slot2 · 2 slots · short prompts · scores

[Report](raw/oss50-slot2.json) · [Console](raw/oss50-slot2.log)

Each arm delivered 76 IDs. Each score row contained 201,088 FP32 values, for 15,282,688 values per arm.

| Arm | Calls | Live refills | Changed IDs | Changed score rows | Same prefix | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| solo | 76 | 0 | 0 | 0 | 0 | 10956.9 |
| exact | 51 | 3 | 0 | 0 | 0 | 10970.8 |

Ordered generation grouped 50 of 68 decode positions into 25 calls (25 of width 2). The grouped calls covered 600 layer checks. Across these calls, 1,407 of 14,400 expert projection uses shared a matrix with another column. Estimated logical weight bytes fell by 22.2% across all decode positions.
