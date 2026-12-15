# Qwen2.5 1.5B with independent CPU slots

The warm queue throughput ratio for four ordered slots versus one was **1.540× (8/8)** with repacked weights. Median time to first token went from 260 to 493 ms. All eight rounds delivered the same token IDs as the one-slot control.

On Qwen2.5 1.5B Instruct Q4_K_M, ordered batching matched the one-slot control at **552 output positions** across the score tests. All **83,868,672 pre-sampling FP32 values** matched by whole-vector SHA-256, as did the generated token IDs. Counts include repeated inputs under different settings. Each comparison held the weight layout and CPU configuration fixed.

Use the [JSON Lines client](../../../../DESKTOP.md#independent-prompts) for a queue of unrelated requests. Choose one, two or four slots with 256 or 512 positions each. Parallel Qwen2.5 allows up to 64 CPU workers because its smallest key and value projections have 256 rows. The [scheduler](../../../../src/desktop/slots.hpp) keeps prompts whole. At generation positions 1 through 255 it can group adjacent slots. At 256 and above it uses one row at a time to preserve attention reduction order.

## Pre-sampling scores

Each row covers eight requests. Calls count the prompt and generation graphs before and after grouping, excluding warmup and reset probes. Groups are shared generation graphs with two, three and four inputs. Fixed-length requests generate between six and thirteen tokens even if the model predicts an end marker. Chat uses the model template and natural stopping. EOS counts requests ending at an end-of-sequence token.

| Test | Layout | Slots | Positions | Calls | Groups 2 / 3 / 4 | Ordinary IDs changed | Ordinary rows changed (same history) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Short](raw/more45-q25.json) | repack | 4 | 76 | 76 → 39 | 7 / 3 / 8 | 12 | 62 (44) |
| [Short](raw/more45-q25-mapped.json) | mapped | 4 | 76 | 76 → 40 | 10 / 4 / 6 | 4 | 53 (41) |
| [Short](raw/batch46-q25-slot2.json) | repack | 2 | 76 | 76 → 51 | 25 / 0 / 0 | 0 | 22 (22) |
| [Short, AVX2](raw/batch46-q25-avx2.json) | repack | 4 | 76 | 76 → 36 | 3 / 8 / 7 | — | — |
| [Longer prompts](raw/batch46-q25-pressure.json) | repack | 4 | 76 | 76 → 34 | 6 / 6 / 8 | 0 | 62 (62) |
| [KV boundary](raw/batch46-q25-boundary.json) | repack | 4 | 76 | 76 → 51 | 11 / 7 / 0 | 8 | 61 (53) |
| [Chat, 4 EOS](raw/batch46-natural-q25.json) | repack | 4 | 48 | 48 → 26 | 6 / 2 / 4 | — | — |
| [Chat, 4 EOS](raw/batch46-natural-mapped-q25.json) | mapped | 4 | 48 | 48 → 28 | 2 / 3 / 4 | — | — |

The ordinary arm uses the server's standard parallel scheduler. Dashes mean that control was omitted. The final column counts all changed score vectors and shows the subset with identical input histories in parentheses. A different generated token changes the input to later steps. All four-arm trials also ran the parallel server with every view serialized. Its results matched one slot.

**Keep the weight layout fixed.** Switching the short one-slot run from repacked to mapped weights changed 76 of 76 score rows and 3 of 8 output ID streams. The forced AVX2 and AVX-512 one-slot runs using the same repacked file matched on all 76 rows. AVX2 here means disabling VNNI and AVX-512 dispatch on the same host.

The repacked boundary run included prompts of 252 and 257 tokens in 512-position slots. All 13 continuations at position 256 or later used singleton graphs. Other runs used 256 positions per slot.

## Warm queue timing

[Eight rounds](raw/batch46-time-q25.json) rotated launch order and the starting task. Each fresh process warmed up before the queue timer began. The clock covered eight prompts and all 76 outputs. Score logging was off. We checked the delivered ID streams against the matching one-slot runs, including the retained short score control.

| Schedule | Median queue (s) | IDs/s | Paired gain vs solo (wins) | First token (ms) | Request latency (ms) | p95 finish (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One slot | 4.796 | 15.85 | — | 260 | 611 | 4.835 |
| Four, serialized | 4.618 | 16.46 | 1.019× (4/8) | 524 | 2065 | 4.857 |
| Four, ordered | 3.085 | 24.64 | 1.540× (8/8) | 493 | 1410 | 3.443 |
| Four, ordinary | 3.547 | 21.43 | — | 577 | 1553 | 3.764 |

Ordered gain against four serialized slots was 1.531× (8/8). Ordinary batching changed 2–25 IDs per round, so its times are descriptive only. Rates and queue times are separate medians. First token and latency are medians from each request's submission. The 95th percentile measures finish time from the start of the whole queue. Consider these per-request waits when choosing how many slots to use.

## Whole command, including startup

The [command benchmark](../commands/commands.py) used a separate queue of eight chat requests with natural stopping, including a deliberate repeat. All six permutations of one, two and four slots ran once. The times below are medians in seconds. Each of the 18 fresh processes per layout loaded the model, rendered the prompts, generated, wrote ordered JSON Lines and shut down. OS file pages could be warm. Within each layout, every command returned identical output bytes. This checks visible responses, order and counts. The driver does not collect vocabulary scores.

| Layout | Inputs | Outputs | EOS | One (s) | Two (s) | Four (s) | Two vs one (wins) | Four vs one (wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [repack](raw/cli46-q25.json) | 315 | 71 | 4 | 5.354 | 4.287 | 4.280 | 1.256× (4/6) | 1.249× (6/6) |
| [mapped](raw/cli46-q25-mapped.json) | 315 | 71 | 4 | 7.035 | 5.817 | 4.925 | 1.209× (5/6) | 1.348× (6/6) |

Reported gains are medians of paired reference time divided by candidate time in the same round. Parentheses count strictly faster rounds. Values below 1 mean the candidate took longer. Separate medians can give a different ratio.

## Scope and reproduction

The trials used the bundled b13171 CPU server on an AMD EPYC 9V74 Linux VM, three workers on guest CPUs 0, 2 and 4, mask `0x15`, greedy sampling, no prompt cache and no GPU layers. AVX-512 VNNI was available. The ordered HTTP runs logged the AVX-512 Q4_K row kernels except when restricted to AVX2. A kernel trace covers a whole process. The score tests separately checked ordered execution and slot ownership per graph. These measurements cover one host and model. They do not establish a Windows or GPU comparison.

The [manifest](manifest.json) lists exact file sizes, hashes and equivalent commands for every report. Run from the repository root. The first two checks work offline. Live examples need the built server and [pinned GGUF](../../../../scripts/fetch_desktop.py). Give each new trial a fresh output file and adjust the CPU list and mask together.

~~~sh
d=results/desktop/batching/qwen25
python3 -BS "$d/audit.py" --require-all
python3 -BS tests/slot_audit.py "$d"/raw/more45-*.json "$d"/raw/batch46-*.json
mkdir -p local-runs
taskset -c 0,2,4 python3 -B tests/slot_replay.py qwen2.5-1.5b --weights repack --slots 4 --steps 6 --scenario short --controls native serial exact --scores --out local-runs/more45-q25.json
taskset -c 0,2,4 python3 -B tests/slot_replay.py qwen2.5-1.5b --weights repack --slots 4 --steps 6 --scenario short --controls native serial exact --rounds 8 --out local-runs/batch46-time-q25.json
taskset -c 0,2,4 python3 -B results/desktop/batching/commands/commands.py qwen2.5-1.5b --weights repack --threads 3 --mask 0x15 --ctx 256 --out local-runs/cli46-q25.json
~~~

The [offline checker](audit.py) uses the [score auditor](../../../../tests/slot_audit.py) and the command driver's byte checks. Stored hashes let you check agreement and report integrity. To recompute the actual score vectors, run the model again.
