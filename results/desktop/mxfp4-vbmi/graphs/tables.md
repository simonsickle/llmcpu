# Routed graph timings

Each time is the median of eight per-arm medians, with four timed graph passes per arm in each pair. The paired speedup is the median of prior time divided by VBMI time within each pair. Values above 1× favor VBMI. The order columns split those ratios by which arm ran first.

## One pass over distinct weights

| Trial | Inputs | Shared experts | Distinct MiB | Prior ms | VBMI ms | Paired | Wins | Prior first | VBMI first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [single](raw/single.json) | 1 | — | 1,210.25 | 40.033 | 40.959 | 0.9749× | 3/8 | 0.9118× | 1.0047× |
| [pair0](raw/pair0.json) | 2 | 0 | 2,420.51 | 82.701 | 76.958 | 0.9778× | 4/8 | 1.1520× | 0.8833× |
| [pair1](raw/pair1.json) | 2 | 1 | 2,117.94 | 81.852 | 85.034 | 0.9587× | 2/8 | 0.9685× | 0.9587× |
| [pair2](raw/pair2.json) | 2 | 2 | 1,815.38 | 75.104 | 76.115 | 0.9880× | 4/8 | 0.9880× | 1.0145× |
| [pair3](raw/pair3.json) | 2 | 3 | 1,512.82 | 63.322 | 66.048 | 0.9668× | 3/8 | 1.0097× | 0.8859× |
| [pair4](raw/pair4.json) | 2 | 4 | 1,210.25 | 70.162 | 70.376 | 0.9930× | 4/8 | 1.0437× | 0.8880× |

## Repeated weights and strip control

| Trial | Inputs | Shared experts | Distinct MiB | Prior ms | VBMI ms | Paired | Wins | Prior first | VBMI first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [single-hot](raw/single-hot.json) | 1 | — | 16.81 | 32.302 | 33.994 | 0.9186× | 3/8 | 0.9186× | 1.0026× |
| [pair3-hot](raw/pair3-hot.json) | 2 | 3 | 21.01 | 56.319 | 53.272 | 0.9373× | 3/8 | 1.0124× | 0.9185× |
| [pair3-strip](raw/pair3-strip.json) | 2 | 3 | 1,512.82 | 58.407 | 61.243 | 0.9878× | 4/8 | 1.0546× | 0.9213× |

The hot trials reuse the same selected expert matrices across all 72 products. The strip trial returns to distinct weights and requests 64 rows per ticket on both arms. Each trial is a separate process. Compare kernels within each row.

## Dispatch checks per graph

Each assembly call computes four output rows per input. The columns below count calls to each entry point and to the corresponding activation preparation. Each trial checks both input variants on both arms before and after the measurements. Hot controls use the same counts as their corresponding distinct-weight trials.

| Trial | Single-input tiles | Paired-input tiles | Single panels | Paired panels | FP32 outputs |
|---|---:|---:|---:|---:|---:|
| single | 207,360 | 0 | 12,960 | 0 | 829,440 |
| pair0 | 414,720 | 0 | 25,920 | 0 | 1,658,880 |
| pair1 | 311,040 | 51,840 | 19,440 | 12,960 | 1,658,880 |
| pair2 | 207,360 | 103,680 | 12,960 | 25,920 | 1,658,880 |
| pair3 | 103,680 | 155,520 | 6,480 | 38,880 | 1,658,880 |
| pair4 | 0 | 207,360 | 0 | 51,840 | 1,658,880 |
| pair3-strip | 103,680 | 155,520 | 6,480 | 9,720 | 1,658,880 |

The nine measured trials compared **1,380,188,160 output values** with the mapped GGML dot. This includes both arms, preflights, warmups and repeated inputs. The [separate smoke run](raw/pair3-smoke.json) checked 26,542,080 values and contributes no speed estimate.

Executable SHA-256 is `d7ba1d02fb285b689f987da3bdaef0466a1c89fbe79ad502442479492892b09e`.
