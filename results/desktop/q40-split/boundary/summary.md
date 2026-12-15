# Mapped Q4_0 prompt boundary

Qwen2.5 1.5B Q4_0, three workers on CPUs 0, 2 and 4. A suppresses splitting and B permits the production gate. Ratios above one favor B. [Protocol and limitations](README.md).

## Warm in-process pairs

Both arms check all 151,936 final-position FP32 values on every call. Times and ratios use separate medians. Win counts require strictly shorter times.

| Tokens | A ms | B ms | Wall ratio | CPU ratio | A first | B first | Four-call blocks |
|---:|---:|---:|---:|---:|---:|---:|---:|
| [15](raw/pp15.json) | 135.871 | 148.313 | 0.9873× (9/20) | 0.9894× (8/20) | 0.9873× | 0.9492× | 0.9436× (4/10) |
| [16](raw/pp16.json) | 158.842 | 145.618 | 1.0723× (14/20) | 1.0761× (14/20) | 1.0169× | 1.1112× | 1.0591× (7/10) |
| [17](raw/pp17.json) | 199.884 | 202.056 | 0.9842× (9/20) | 0.9826× (9/20) | 0.9468× | 1.0484× | 1.0147× (6/10) |
| [24](raw/pp24.json) | 303.607 | 290.958 | 1.0146× (10/20) | 1.0166× (10/20) | 1.0922× | 0.9839× | 1.0496× (6/10) |
| [31](raw/pp31.json) | 312.566 | 329.831 | 0.9655× (8/20) | 0.9658× (7/20) | 1.0586× | 0.9352× | 0.9428× (4/10) |
| [32](raw/pp32.json) | 250.560 | 246.106 | 1.0279× (12/20) | 1.0333× (12/20) | 1.0256× | 1.0730× | 1.0264× (6/10) |
| [33](raw/pp33.json) | 303.318 | 301.608 | 1.0038× (11/20) | 1.0143× (11/20) | 1.1026× | 0.9992× | 1.0380× (7/10) |
| [48](raw/pp48.json) | 403.376 | 363.577 | 1.0334× (12/20) | 1.0370× (12/20) | 1.1812× | 0.9618× | 1.0250× (6/10) |
| [64](raw/pp64.json) | 521.826 | 487.092 | 1.0739× (14/20) | 1.0763× (14/20) | 1.0905× | 1.0720× | 1.0404× (6/10) |

### Measured dispatch and faults

All three workers enter 27 down projections in each call. A executes zero split panels. The B counts below are constant across its timed calls. The final two columns sum process faults over all 40 timed calls at that length.

| Tokens | Gate checks per call | B ×16 panels | B ×32 panels | B ordinary tail tokens | Minor faults | Major faults |
|---:|---:|---:|---:|---:|---:|---:|
| 15 | 0 | 0 | 0 | 15 | 0 | 0 |
| 16 | 81 | 729 | 0 | 0 | 0 | 0 |
| 17 | 81 | 729 | 0 | 1 | 0 | 0 |
| 24 | 81 | 729 | 0 | 8 | 0 | 0 |
| 31 | 81 | 729 | 0 | 15 | 0 | 0 |
| 32 | 81 | 0 | 729 | 0 | 0 | 0 |
| 33 | 81 | 0 | 729 | 1 | 0 | 0 |
| 48 | 81 | 729 | 729 | 0 | 0 | 0 |
| 64 | 81 | 0 | 1458 | 0 | 0 | 0 |

At 15 tokens neither arm reaches the gate. Its ratio measures variation between identical paths. The profiler checks split-panel pointers and counts during the timed call. This adds work to the split arm.

## Separate llama-bench processes

Each row uses three rotations with one prompt and one generation sample per launch after warmup. Generation uses eight new tokens and serves as a control. Ratios pair the two AVX-512 arms in the same rotation. All stock samples remain in the raw files.

| Tokens | Stock prompt IDs/s | A prompt IDs/s | B prompt IDs/s | Prompt ratio | Generation ratio |
|---:|---:|---:|---:|---:|---:|
| [16](raw/split50-16.json) | 43.161 | 95.547 | 86.726 | 0.9077× (1/3) | 1.1225× (3/3) |
| [17](raw/split50-17.json) | 37.667 | 72.574 | 79.874 | 1.1027× (3/3) | 1.0074× (2/3) |
| [31](raw/split50-31.json) | 43.393 | 84.208 | 112.635 | 1.2233× (2/3) | 0.9715× (1/3) |
| [48](raw/split50-48.json) | 45.525 | 93.271 | 101.069 | 1.1225× (3/3) | 0.9441× (0/3) |
| [509](raw/split50-509.json) | 58.604 | 126.232 | 121.877 | 1.0297× (2/3) | 0.6216× (0/3) |

Startup and scheduling conditions differ between the two experiments. Use each series separately. Three fresh rotations alone provide little evidence for choosing an exact threshold.
