# GPT-OSS 20B · MXFP4 row scheduling on fixed inputs

Ordered two-input replay matched all 64 singleton winners and all 12,869,632 FP32 scores in each of 40 passes. The production scheduler and the 64-, 160- and 480-row overrides each passed.

This CPU experiment replays a public database prompt and 64 known target IDs. It measures how long the mapped model spends evaluating those inputs. It does not measure generated tokens per second, assistant acceptance, end-to-end response time or GPU performance.

The prompt and inputs are identical across runs. An ordinary two-input graph can change the scores and expert choices relative to processing one ID at a time. The [routing controls](../routes/README.md) document that difference. Ordered pairs use LLMCPU_STABLE=15 to preserve singleton scores. Both two-input studies keep the graph width fixed when comparing row schedules. See the [protocol](protocol.md).

## Correctness and coverage

| Study | Graph | Warm-ups | Measured | Changed score rows | Changed winners | Score hash prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [mxreal53-stable-proof.json](raw/mxreal53-stable-proof.json) | Ordered width two | 4 | 0 | 0 | 0 | 21419f621117b1af |
| [mxreal53-stable-time.json](raw/mxreal53-stable-time.json) | Ordered width two | 4 | 32 | 0 | 0 | 21419f621117b1af |

The changed columns compare each graph with singleton execution. Within a study, every arm matched the corresponding independent control on every replay. This covers 64 winners and 12,869,632 FP32 scores, plus the final prompt vector, in each pass. Score fingerprints are checked after each pass. A changed winner in the ordinary two-input control cannot affect later inputs because the history is fixed.

| Study | Setup s | Peak MiB | Warm checks | Active expert visits | One-input gates | Two-input gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mxreal53-stable-proof.json | 0.715 | 9886.2 | 2304 | 14334 | 3 | 2304 |
| mxreal53-stable-time.json | 0.688 | 9886.1 | 2304 | 14334 | 3 | 2304 |

Warm checks count expert projections in one warm-up after prefill. Active visits sum experts with at least one routed input in those projections. Gates count scheduler calls per worker per pass. Each pass also has 69 unchanged prompt-width calls per worker. Three one-input calls come from the cropped final prompt layer. Each two-input pass has 2,304 calls per worker at that width.

| Graph | Rows | Projections | Active visits | Planned strips | Overrides per worker |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordered pairs | Default | 2304 | 14334 | 0 | 0 |
| Ordered pairs | 64 | 2304 | 14334 | 645030 | 2304 |
| Ordered pairs | 160 | 2304 | 14334 | 258012 | 2304 |
| Ordered pairs | 480 | 2304 | 14334 | 86004 | 2304 |

The warm-up observer checked the actual inputs to each projection and the production partition calculation. Zero planned strips denotes the original dynamic scheduler. The observer does not count individual ticket claims.

## Ordered width two · [mxreal53-stable-time.json](raw/mxreal53-stable-time.json)

At the same two-input graph width, 64 rows gave 0.988× (3/8), 160 rows gave 1.007× (5/8), 480 rows gave 1.049× (5/8). A ratio below one means the override took longer. Each ratio divides the default time by the tested time in the same round. The summary reports the median of eight ratios, their median absolute deviation and the number of faster rounds.

| Rows | Median ms | Mean ms | CPU ms | Prompt ms | Gap ms | Ratio | MAD | Default first | Override first | Minor | Major | Block inputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 3918.9 | 3984.8 | 11729.1 | 801.6 | 3.8 | — | — | — | — | 0 | 0 | 0 |
| 64 | 3976.9 | 3905.6 | 11901.2 | 825.9 | 4.0 | 0.988 | 0.021 | 0.985 | 0.995 | 0 | 0 | 0 |
| 160 | 3841.3 | 3806.7 | 11497.1 | 836.2 | 3.6 | 1.007 | 0.054 | 0.959 | 1.153 | 0 | 0 | 0 |
| 480 | 3694.8 | 3701.4 | 11058.2 | 801.1 | 3.8 | 1.049 | 0.087 | 1.177 | 1.011 | 0 | 0 | 0 |

Wall and process CPU time cover the 64 fixed positions. Prompt and gap columns are separate medians of excluded work. The final three counters sum all measured call intervals for the corresponding arm. Order-specific ratios use only the matching rounds. Warm-ups are excluded.

| Round | Execution order | Default ms | 64 ms | 160 ms | 480 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | D → 64 → 480 → 160 | 3932.5 | 4000.8 | 4130.1 | 3348.8 |
| 2 | 64 → 160 → D → 480 | 4382.7 | 4374.2 | 3798.4 | 3715.6 |
| 3 | 160 → 480 → 64 → D | 3884.0 | 4079.6 | 3368.2 | 3935.2 |
| 4 | 480 → D → 160 → 64 | 3905.3 | 3952.9 | 3884.2 | 3673.9 |
| 5 | 480 → D → 160 → 64 | 3835.5 | 3631.1 | 3974.7 | 4094.2 |
| 6 | 160 → 480 → 64 → D | 4053.0 | 4104.6 | 4021.4 | 3916.2 |
| 7 | 64 → 160 → D → 480 | 4370.7 | 3438.0 | 3590.5 | 3392.9 |
| 8 | D → 64 → 480 → 160 | 3514.6 | 3663.6 | 3686.0 | 3534.7 |

D marks the unmodified default. Every row retains all call intervals, including faults and scheduling delays. These are repeated observations from one process.

## Resource accounting

Each table uses Linux process counters from before input parsing through model teardown. The last row sums the disjoint phases. Other includes setup, output between passes and cleanup. Input and output blocks are resource counters. A zero count does not imply that weights were untouched.

### mxreal53-stable-proof.json

| Phase | Minor faults | Major faults | Block inputs | Block outputs | Voluntary switches | Involuntary switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reset and prefill | 137837 | 28 | 4160 | 0 | 205 | 198 |
| warm calls | 23571 | 5 | 16 | 0 | 418 | 763 |
| timed calls | 0 | 0 | 0 | 0 | 0 | 0 |
| between calls | 0 | 0 | 0 | 0 | 0 | 2 |
| hashes | 0 | 0 | 0 | 0 | 0 | 1 |
| other | 57325 | 0 | 0 | 0 | 7 | 7 |
| all | 218733 | 33 | 4176 | 0 | 630 | 971 |

### mxreal53-stable-time.json

| Phase | Minor faults | Major faults | Block inputs | Block outputs | Voluntary switches | Involuntary switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reset and prefill | 138389 | 3 | 0 | 0 | 187 | 404 |
| warm calls | 23126 | 1 | 0 | 0 | 347 | 568 |
| timed calls | 0 | 0 | 0 | 0 | 2065 | 1436 |
| between calls | 0 | 0 | 0 | 0 | 7 | 0 |
| hashes | 0 | 0 | 0 | 0 | 0 | 22 |
| other | 57319 | 0 | 0 | 0 | 4 | 9 |
| all | 218834 | 4 | 0 | 0 | 2610 | 2439 |

## Reproduction

The host reported AMD EPYC 9V74 80-Core Processor. The pool had three workers on logical CPUs 0, 2, 4 with strict affinity and zero polling. The Linux CPU quota was 400000 100000. The memory limit was 17179869184 bytes.

The [manifest](manifest.json) records executable, library, capture and source identities. Use the [build and replay instructions](protocol.md) for new runs. The following checks run without a model from the repository root.

~~~bash
python3 -BS results/desktop/mxfp4-tickets/model/results.py --check
python3 -BS results/desktop/mxfp4-tickets/model/test_study.py
~~~
