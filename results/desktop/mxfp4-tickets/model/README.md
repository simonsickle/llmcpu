# GPT-OSS 20B · MXFP4 row scheduling on fixed inputs

Ordered two-input replay matched all 64 singleton winners and all 12,869,632 FP32 scores in each of 4 passes. The production scheduler and the 64-, 160- and 480-row overrides each passed.

This CPU experiment replays a public database prompt and 64 known target IDs. It measures how long the mapped model spends evaluating those inputs. It does not measure generated tokens per second, assistant acceptance, end-to-end response time or GPU performance.

The prompt and inputs are identical across runs. An ordinary two-input graph can change the scores and expert choices relative to processing one ID at a time. The [routing controls](../routes/README.md) document that difference. Ordered pairs use LLMCPU_STABLE=15 to preserve singleton scores. Both two-input studies keep the graph width fixed when comparing row schedules. See the [protocol](protocol.md).

## Correctness and coverage

| Study | Graph | Warm-ups | Measured | Changed score rows | Changed winners | Score hash prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [mxreal53-stable-proof.json](raw/mxreal53-stable-proof.json) | Ordered width two | 4 | 0 | 0 | 0 | 21419f621117b1af |

The changed columns compare each graph with singleton execution. Within a study, every arm matched the corresponding independent control on every replay. This covers 64 winners and 12,869,632 FP32 scores, plus the final prompt vector, in each pass. Score fingerprints are checked after each pass. A changed winner in the ordinary two-input control cannot affect later inputs because the history is fixed.

| Study | Setup s | Peak MiB | Warm checks | Active expert visits | One-input gates | Two-input gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mxreal53-stable-proof.json | 0.715 | 9886.2 | 2304 | 14334 | 3 | 2304 |

Warm checks count expert projections in one warm-up after prefill. Active visits sum experts with at least one routed input in those projections. Gates count scheduler calls per worker per pass. Each pass also has 69 unchanged prompt-width calls per worker. Three one-input calls come from the cropped final prompt layer. Each two-input pass has 2,304 calls per worker at that width.

| Graph | Rows | Projections | Active visits | Planned strips | Overrides per worker |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordered pairs | Default | 2304 | 14334 | 0 | 0 |
| Ordered pairs | 64 | 2304 | 14334 | 645030 | 2304 |
| Ordered pairs | 160 | 2304 | 14334 | 258012 | 2304 |
| Ordered pairs | 480 | 2304 | 14334 | 86004 | 2304 |

The warm-up observer checked the actual inputs to each projection and the production partition calculation. Zero planned strips denotes the original dynamic scheduler. The observer does not count individual ticket claims.

The archived passes are verification runs only.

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

## Reproduction

The host reported AMD EPYC 9V74 80-Core Processor. The pool had three workers on logical CPUs 0, 2, 4 with strict affinity and zero polling. The Linux CPU quota was 400000 100000. The memory limit was 17179869184 bytes.

The [manifest](manifest.json) records executable, library, capture and source identities. Use the [build and replay instructions](protocol.md) for new runs. The following checks run without a model from the repository root.

~~~bash
python3 -BS results/desktop/mxfp4-tickets/model/results.py --check
python3 -BS results/desktop/mxfp4-tickets/model/test_study.py
~~~
