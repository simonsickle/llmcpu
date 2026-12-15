# Corrected graph measurements

Each row has eight paired rounds. Raw and x32 are median milliseconds per graph after warmup. Take the median of six calls per arm and divide raw by x32 within each pair. The speedup column gives the median of those ratios. Higher than 1× favors x32. Order splits show the four raw-first and four x32-first ratios as separate medians.

The 128-call estimate charges each x32 call one 128th of its matrix setup time. Payback is the first whole call count whose estimated savings exceed setup, using the median paired difference in milliseconds. It has no finite estimate when that difference is zero or negative.

## Full output matrices

| Width × rows | Study | Inputs | Raw ms | x32 ms | Speedup | Wins | Raw first / x32 first | 128 calls | Payback calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 × 151,936 | pilot | 1 | 4.9324 | 5.6107 | 0.8935× | 0/8 | 0.8831× / 0.9137× | 0.6892× | none |
| 2,880 × 201,088 | pilot | 1 | 19.1855 | 21.7194 | 0.8815× | 0/8 | 0.8676× / 0.8899× | 0.7839× | none |
| 1,024 × 151,936 | reuse | 1 | 3.6520 | 5.6278 | 0.6865× | 1/8 | 0.6775× / 0.7007× | 0.5196× | none |
| 1,024 × 151,936 | reuse | 2 | 5.1825 | 6.5316 | 0.8108× | 0/8 | 0.8175× / 0.7981× | 0.6390× | none |
| 1,024 × 151,936 | reuse | 4 | 6.9364 | 9.7535 | 0.7428× | 1/8 | 0.6926× / 0.7839× | 0.6290× | none |
| 2,880 × 201,088 | reuse | 1 | 17.9046 | 20.4351 | 0.8711× | 0/8 | 0.8692× / 0.8836× | 0.7849× | none |
| 2,880 × 201,088 | reuse | 2 | 20.5712 | 26.2481 | 0.8073× | 0/8 | 0.7820× / 0.8239× | 0.7458× | none |
| 2,880 × 201,088 | reuse | 4 | 24.3765 | 29.4687 | 0.8203× | 0/8 | 0.8321× / 0.8062× | 0.7638× | none |

## Smaller warm matrices

| Width × rows | Study | Inputs | Raw ms | x32 ms | Speedup | Wins | Raw first / x32 first | 128 calls | Payback calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 × 3,072 | pilot | 1 | 0.0427 | 0.0230 | 1.8508× | 8/8 | 1.8508× / 1.8567× | 0.3931× | 559 |
| 2,880 × 4,096 | pilot | 1 | 0.1475 | 0.0860 | 1.6810× | 8/8 | 1.4988× / 1.7434× | 0.4409× | 535 |
| 1,024 × 3,072 | reuse | 1 | 0.0464 | 0.0260 | 1.7927× | 8/8 | 1.7042× / 2.0219× | 0.4184× | 531 |
| 1,024 × 3,072 | reuse | 2 | 0.0774 | 0.0382 | 2.0238× | 8/8 | 2.0024× / 2.0284× | 0.6353× | 274 |
| 1,024 × 3,072 | reuse | 4 | 0.1282 | 0.0698 | 1.8460× | 8/8 | 1.8388× / 1.8494× | 0.8394× | 182 |
| 2,880 × 4,096 | reuse | 1 | 0.1508 | 0.1138 | 1.4026× | 8/8 | 1.1422× / 1.6884× | 0.5345× | 494 |
| 2,880 × 4,096 | reuse | 2 | 0.2829 | 0.1767 | 1.6776× | 8/8 | 1.4174× / 1.9635× | 0.8085× | 205 |
| 2,880 × 4,096 | reuse | 4 | 0.4794 | 0.2945 | 1.6107× | 8/8 | 1.3898× / 1.8021× | 0.9791× | 136 |

## Packing and first touch

Each matrix incurs one additional copy before any graph timing. The Linux process RSS readings come from /proc/self/status. Peak RSS is the process high-water mark reported separately by getrusage, which can reflect an earlier matrix. The two counters can differ slightly. All memory figures use MiB.

| Width × rows | Study | Copy | Setup ms | RSS before → after | RSS change | Peak RSS | Minor / major faults |
|---|---|---:|---:|---:|---:|---:|---:|
| 1,024 × 3,072 | pilot | 3.19 | 10.929 | 7.55 → 12.27 | +4.72 | 12.02 | 1,198 / 0 |
| 1,024 × 151,936 | pilot | 157.65 | 217.202 | 164.56 → 322.21 | +157.65 | 321.93 | 40,358 / 0 |
| 2,880 × 4,096 | pilot | 11.95 | 31.287 | 20.65 → 32.60 | +11.95 | 323.68 | 3,060 / 0 |
| 2,880 × 201,088 | pilot | 586.82 | 339.784 | 595.52 → 1182.34 | +586.82 | 1182.04 | 150,227 / 0 |
| 1,024 × 3,072 | reuse | 3.19 | 10.699 | 7.70 → 12.42 | +4.72 | 12.18 | 1,198 / 0 |
| 1,024 × 151,936 | reuse | 157.65 | 218.031 | 164.87 → 322.52 | +157.65 | 322.23 | 40,358 / 0 |
| 2,880 × 4,096 | reuse | 11.95 | 24.241 | 23.73 → 35.68 | +11.95 | 329.11 | 3,060 / 0 |
| 2,880 × 201,088 | reuse | 586.82 | 283.568 | 598.59 → 1185.42 | +586.82 | 1185.13 | 150,227 / 0 |

## Checks

- pilot checked 47,545,344 graph FP32 values and 91,392 direct guarded FP32 values.
- reuse checked 332,817,408 graph FP32 values and 91,392 direct guarded FP32 values.

Both runs used executable SHA-256 `77c35818095218025f5570fc6ee529bfa43d74e8fc05ae67462858542ecbfb95`.
