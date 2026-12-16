# Independent prompts on one CPU model

On an AMD EPYC 9V74 Linux VM, four ordered slots finished an eight-request queue **1.24× as fast on Granite** and **1.49× as fast on Qwen3 0.6B** as submitting one prompt at a time. Both settings used the same three CPU workers and exactly the same delivered token IDs. The comparison includes all eight rotations for each model. It excludes server startup. Use the [JSON Lines client](../../../DESKTOP.md#independent-prompts) to process your own queue.

| Model | IDs/s with one slot | IDs/s with four | Paired queue gain | Faster rounds | Median first token | p95 finish from queue start |
|---|---:|---:|---:|---:|---:|---:|
| Granite 3.0 1B A400M Q4_K_M | 38.84 | 45.07 | 1.236× | 7/8 | 104 → 246 ms | 1.978 → 1.748 s |
| Qwen3 0.6B Q8_0 | 24.35 | 35.20 | 1.493× | 8/8 | 157 → 356 ms | 3.157 → 2.485 s |

These are the [guarded runtime results](batch44/README.md). The rates are separate medians. Each paired gain is the median of the eight one-slot times divided by their matching four-slot times. Eight short requests produced 76 IDs per queue. Each launch filled a free slot as soon as it could. The workers shared the affinity mask `0x15` on guest CPUs 0, 2 and 4, with AVX-512 VNNI available. The desktop CPU server used the pinned b13171 sources, repacked weights, 256 positions per slot, greedy sampling and no GPU layers.

**Interactive requests wait longer.** On Granite, median time from submission to finish rose from 237 to 717 ms. On Qwen it rose from 392 to 991 ms. Later jobs can begin sooner because they no longer have to wait behind every earlier prompt. The benchmark measures a queue with pending work. A single user waiting for a reply benefits from the single-slot client.

For a separate [whole-command test](commands/README.md), we enabled natural stopping and included startup and shutdown. Four slots finished 1.33× as fast as one on Qwen3 0.6B. The short Granite queue broke even.

The [combined launcher replay](rebuild83/README.md) checks the candidate's native CPU server and the exact JSON Lines command together against the previous release. Eight interleaved Qwen3 field questions used 3,928 prompt evaluations with fresh processing, 1,368 with whole blocks and 1,160 with partial reuse. A complete window and an early end of input each matched all 5,621,632 checked FP32 scores per arm. The [case table](rebuild83/summary.md) records command output digests and coverage. These are correctness checks.

The [short-window replay](rebuild89/README.md) found that partial reuse could waste a whole block by keeping the last request in place after the input ended. The corrected planner moved the second answer from sixth to fourth in service order and cut prompt work from 3,588 to 3,332 tokens on eight long Qwen3 requests. All 9,723,904 checked scores matched in each arm. The [results](rebuild89/summary.md) exclude the original rejected trial. An [independent check](rebuild89-oracle/README.md) covers 13,278 layouts and 26 streaming comparisons.

The [eight-slot replay](rebuild85/README.md) covers eleven independent questions per model. Qwen3 and Granite matched 15,193,600 and 4,866,345 pre-sampling scores respectively across the previous server and the one-, four- and eight-slot commands. The initial checker expected sixteen HTTP threads for eight slots. Both launches correctly capped the pool at eight. The archive preserves both rejections and the new runs with the corrected check. [Qwen2.5 1.5B](rebuild83/summary.md) also matched 13,370,368 scores across the previous server and the one- and four-slot commands.

A separate [eight-slot experiment](eight/README.md) exercised every graph width from five to eight. Across seven score runs, the wider policy matched 1,636 single-user outputs and 149,075,288 FP32 scores. In two shaped queues with 300 output IDs each, eight slots needed 101 model calls on Qwen3 and 102 on Granite. These counts include prefill. The extra calls avoided by grouping can reduce repeated weight reads, but call counts alone do not establish a speedup.

The [timed queues](eight/README.md#end-to-end-queue-throughput) used 16 requests with 184 generated IDs in total. Eight slots beat four in every round on both models. The median paired gains were **1.187× on Qwen3** and **1.154× on Granite**. This favored finishing the queue at the expense of an individual request's latency. Median time to the first ID rose from 241 to 369 ms on Qwen3 and from 163 to 284 ms on Granite. The servers stayed up for each queue. These timings exclude setup and use fixed output lengths.

When requests finish at different times, the remaining slots can have gaps. A [four-slot experiment](eight/gaps/four/study/summary.md) grouped those remaining requests and needed 3,007 model calls instead of 3,694 across the score runs. All 15 nonempty slot combinations were exercised. Granite and Qwen3 matched 4,972 generated IDs and 500,940,036 scores per arm against their respective single-slot controls across both cache sizes, weight layouts and CPU dispatch settings. The 18.6% reduction measures calls. Wall time needs a separate comparison.

For [Qwen2.5 1.5B](qwen25/README.md), we checked each weight layout against its own one-slot reference and tested the attention boundary with repacked weights. Use the same layout for all runs when checking an answer.

## Why keep the rows ordered?

Ordinary parallel batching can change floating-point reductions even when all requests are greedy. On Granite, the original multi-slot scheduler in the same executable changed between 9 and 33 delivered IDs in every timing round. On Qwen it kept all the short answers and beat ordered batching in five of eight rounds. However, its scores changed on 14 rows in the Qwen boundary check. Some later scores can differ simply because earlier decisions changed. The [score report](batch44/README.md#ordinary-parallel-batching) counts differences while histories were still identical separately.

The [server](../../../src/desktop/slots.hpp) keeps prompts separate. A generation step can share one graph with adjacent, independent slot IDs while each position is below 256. It keeps the single-sequence reduction order and leaves later positions on individual graphs across the CPU attention boundary. This trades some throughput for matching a one-slot control. Each accelerated request uses the same weights and sampling rules as its paired control. Different weight layouts can [produce different answers](../weight-layouts.md).

The score runs hash every FP32 vocabulary vector immediately before sampling. The guarded build matched **1,025 positions and 110,819,103 FP32 values** in the ordered arm, including separate AVX2 controls, natural chat-template stops, mapped weights and the 512-position boundary. These counts include repeated settings. Timed runs omit the score hashes and check delivered ID streams independently. The test compares the selected models and inputs against this build with one slot. There was no GPU run or native Windows timing.

## Reproduce the controls

For repeated questions about one document, [one slot with complete prefix blocks](prefix-blocks/release/README.md) reused 7,168 tokens on each model. Across four paired launches, it finished the eight requests 3.89× as fast on Qwen3 0.6B and 2.91× as fast on Granite as recomputing each prompt in the same slot. All 64 generated IDs and all 64 vocabulary score rows per model matched fresh computation. Automatic caching changed 56 rows per model and 22 generated IDs on Granite. [Try the shared-document commands](../../../DESKTOP.md#shared-documents).

The [Qwen2.5 rebuild checks](qwen25/rebuilds/README.md) compare complete score vectors across the original run, a fresh Linux build and the AVX2-only build.

The [GPT-OSS 20B experiment](gpt-oss/README.md) uses four 256-token slots on one mapped model. It reproduced all 15,282,688 checked scores while reducing 76 calls to 34 on a short queue. This experimental server is separate from the JSON Lines client.

Run from the repository root with the bundled Linux CPU server and local GGUFs. Choose allowed CPU IDs and a new output path on each machine. The [manifest](batch44/raw-map.json) gives commands, file sizes and hashes for every run. Run the score check and benchmark separately.

```sh
mkdir -p local-runs
taskset -c 0,2,4 python3 tests/slot_replay.py granite-moe --slots 4 --weights repack --steps 6 --controls native serial exact --scores --out local-runs/slot-scores.json
taskset -c 0,2,4 python3 tests/slot_replay.py granite-moe --slots 4 --weights repack --steps 6 --controls native serial exact --rounds 8 --out local-runs/slot-time.json
python3 tests/slot_audit.py local-runs/slot-scores.json local-runs/slot-time.json
```

To check the stored evidence offline, run the following commands from the repository root.

```sh
python3 -BS results/desktop/batching/validate.py pilot43 batch44
python3 -BS results/desktop/batching/test_validate.py
python3 -B tests/slot_fixtures.py
c++ -std=c++17 tests/slot_windows.cpp -o local-runs/slot_windows
local-runs/slot_windows
```

The validator checks reports against their byte sizes and SHA-256 digests, recalculates rates, timings, score comparisons and tables, and compares common workloads across builds. No raw model scores are retained. A hash can check agreement with the recorded value. Reproducing the original computation requires running the model.

The [earlier pilot](pilot43/README.md) used the same scheduling algorithm with fewer worker and model checks. The guarded build also verifies the expected number of experts, the thread count and the availability of the paired FP32 router on Granite. The pilot records use a different executable digest. They are kept separate throughout.
