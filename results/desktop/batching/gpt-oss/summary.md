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
