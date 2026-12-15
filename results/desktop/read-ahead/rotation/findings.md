# GPT-OSS 20B with every launch order

Adding next-layer forecasts and advice to early router reads gave **0.924× (6/18)** for launch through the eighth output ID. For the first request alone the result was **0.907× (6/18)**. With ordinary layer reads as the control, the two changes together gave **1.055× (10/18)** for launch through completion.

All 54 launches began with zero GGUF pages resident. All prompt hashes and all 108 output ID hashes matched their references. The server used three CPU workers on mask `0x15`. The second request reused the same process with prompt caching disabled.

## Matched comparisons

**Layer** advises the current layer’s selected weights. **Meta** also prioritizes router data. **Issue** adds next-layer scoring and predicted reads to Meta. Every cell gives the median of control time divided by candidate time within a round. Parentheses show strict wins for the candidate. A ratio above 1× favors the candidate. Pooled rows include all rounds without filtering.

Launch includes server startup and the first request. Request excludes setup and the separate prompt-length check. After first covers the remaining seven output IDs and completion overhead. Repeat measures the second request alone.

| Candidate vs control | Prompt | Launch to first ID | Launch to finish | Request | After first | Repeat |
|---|---|---:|---:|---:|---:|---:|
| Issue vs Meta | The | 1.086× (5/6) | 1.103× (3/6) | 1.107× (3/6) | 0.940× (2/6) | 0.986× (3/6) |
| Issue vs Meta | Short question | 0.870× (1/6) | 0.889× (1/6) | 0.907× (1/6) | 0.994× (3/6) | 1.058× (5/6) |
| Issue vs Meta | Python function | 0.903× (2/6) | 0.870× (2/6) | 0.865× (2/6) | 0.922× (2/6) | 0.992× (3/6) |
| Issue vs Meta | **Pooled** | 0.919× (8/18) | 0.924× (6/18) | 0.907× (6/18) | 0.955× (7/18) | 1.010× (11/18) |
| Issue vs Layer | The | 1.469× (6/6) | 1.279× (6/6) | 1.235× (5/6) | 1.036× (5/6) | 0.984× (1/6) |
| Issue vs Layer | Short question | 0.892× (2/6) | 0.931× (2/6) | 0.932× (2/6) | 1.046× (5/6) | 1.060× (4/6) |
| Issue vs Layer | Python function | 0.854× (2/6) | 0.831× (2/6) | 0.839× (2/6) | 0.948× (1/6) | 0.918× (2/6) |
| Issue vs Layer | **Pooled** | 1.077× (10/18) | 1.055× (10/18) | 0.995× (9/18) | 1.022× (11/18) | 0.992× (7/18) |
| Meta vs Layer | The | 1.370× (5/6) | 1.244× (4/6) | 1.018× (3/6) | 1.121× (4/6) | 0.987× (3/6) |
| Meta vs Layer | Short question | 0.971× (3/6) | 0.980× (2/6) | 0.972× (2/6) | 1.075× (4/6) | 0.916× (2/6) |
| Meta vs Layer | Python function | 0.849× (2/6) | 0.885× (1/6) | 0.926× (1/6) | 0.988× (2/6) | 0.948× (2/6) |
| Meta vs Layer | **Pooled** | 1.022× (10/18) | 0.981× (7/18) | 0.978× (6/18) | 1.044× (10/18) | 0.953× (7/18) |

## Absolute times and process reads

Times are medians in seconds. Linux counters cover launch through the first completion, including other files read by the server. Each prompt label links to all six rounds.

| Prompt | Arm | Setup | Launch to first ID | Launch to finish | Request | After first | Repeat | Read GiB | Major faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [The](tiny.json) | Layer | 0.860 | 1.643 | 3.310 | 2.459 | 1.738 | 0.811 | 4.990 | 102 |
|  | Meta | 0.562 | 1.112 | 2.811 | 2.202 | 1.526 | 0.820 | 4.966 | 99 |
|  | Issue | 0.597 | 1.037 | 2.801 | 2.100 | 1.621 | 0.836 | 4.977 | 111.5 |
| [Short question](short.json) | Layer | 0.502 | 2.032 | 2.853 | 2.355 | 0.802 | 1.199 | 7.097 | 195.5 |
|  | Meta | 0.465 | 2.220 | 2.987 | 2.486 | 0.759 | 1.214 | 7.083 | 205 |
|  | Issue | 0.530 | 2.416 | 3.165 | 2.681 | 0.771 | 1.162 | 7.083 | 203.5 |
| [Python function](code.json) | Layer | 0.511 | 2.550 | 3.404 | 2.894 | 0.873 | 1.443 | 8.360 | 218.5 |
|  | Meta | 0.527 | 2.858 | 3.681 | 3.172 | 0.872 | 1.532 | 8.334 | 207 |
|  | Issue | 0.506 | 2.870 | 3.945 | 3.434 | 0.917 | 1.566 | 8.341 | 209.5 |

## What reached memory

Each predicted window spans 2 MiB. Needed means the next layer selected that expert. Ready means all window pages were resident at the check before ordinary demand hints. Counts sum first requests. Changes are paired medians for Issue minus Meta. Expert advice adds ordinary expert hints and forecast windows, excluding startup hints. Neither counter can measure physical device traffic.

| Prompt | Sent | Needed | Ready | Δ expert advice (MiB) | Δ process reads (MiB) |
|---|---:|---:|---:|---:|---:|
| The | 803 | 767 | 765 | +24.11 | +12.00 |
| Short question | 1,012 | 988 | 984 | +73.09 | +0.00 |
| Python function | 922 | 882 | 882 | +92.07 | +10.23 |
| **Pooled** | 2,737 | 2,637 | 2,631 | +73.09 | +10.23 |

Across all first requests, 96.3% of proposed windows were needed and 96.1% were both needed and ready. Repeats received 3,519.20 MiB of expert advice in total.

## Sensitivity to launch order

Each candidate ran before each control three times per prompt and after it three times. The last two columns split launch-to-finish ratios by order. The setup column shows how much elapsed time could differ before a forecast was possible. Each order subgroup has only three pairs.

| Prompt | Candidate vs control | Setup | Earlier | Later |
|---|---|---:|---:|---:|
| The | Issue vs Meta | 1.122× (4/6) | 0.918× (1/3) | 1.215× (2/3) |
| The | Issue vs Layer | 1.551× (5/6) | 1.346× (3/3) | 1.213× (3/3) |
| The | Meta vs Layer | 1.378× (4/6) | 1.166× (2/3) | 1.321× (2/3) |
| Short question | Issue vs Meta | 0.877× (2/6) | 0.929× (1/3) | 0.849× (0/3) |
| Short question | Issue vs Layer | 1.032× (3/6) | 1.163× (2/3) | 0.916× (0/3) |
| Short question | Meta vs Layer | 1.089× (4/6) | 0.974× (1/3) | 0.986× (1/3) |
| Python function | Issue vs Meta | 1.059× (5/6) | 0.817× (0/3) | 1.033× (2/3) |
| Python function | Issue vs Layer | 0.946× (2/6) | 0.740× (0/3) | 1.032× (2/3) |
| Python function | Meta vs Layer | 0.909× (2/6) | 0.906× (1/3) | 0.864× (0/3) |

## Data and identity

The [individual comparisons](pairs.csv) retain every ratio, order and counter change. Order uses L for Layer, M for Meta and I for Issue. The journal digests below cover the original launch plan, all 18 compact row records per prompt and the completion marker. The full JSON preserves the values and insertion order required to reconstruct those exact bytes.

* GGUF SHA-256 `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`
* Server SHA-256 `41b37ba1bd4f6f588cfc2e7fc94d4c7d65c16046a70d0ddc3d82711d48f644e5`
* The journal SHA-256 `6bcfc2c11757cc7ad3e2f9d59827a3c4dcaccbebae4f992e503b85683700f56e`
* Short question journal SHA-256 `f82c4f8d1d7c5d68fce6844b96f3271488886a92a2339c1bb6bc09ae42767d61`
* Python function journal SHA-256 `cc2ee4cc883fb74f95466b083291476b441fb624f6fc4f9e40891b79a6b1fa49`
