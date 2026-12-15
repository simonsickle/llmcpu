# Mapped Qwen2.5 Q4_0 latency on a warm CPU server

With 128 and 256 input tokens, the median paired first-token speedups were **1.104× (18/24)** and **1.084× (18/24)**. The corresponding whole-request ratios were 1.043× (15/24) and 1.077× (20/24). The 15-token control used neither wide prompt kernel yet gave 1.029× (14/24) for the first token and **1.112× (14/24) for the whole request**. That control exceeds both longer whole-request ratios, so this run cannot establish an end-to-end gain from splitting.

This experiment tests splitting the K=8,960 down projection on Qwen2.5 1.5B Q4_0. Both arms set `LLMCPU_AVX512=1`. A sets `LLMCPU_Q40_LARGE=0` for the usual kernel. B leaves it unset to permit the AVX-512 VNNI split kernel. Ratios are A time divided by B time. Above 1 favors B. A win means strictly less time for B. Each process ran one four-input, four-output warmup followed by one uncached, 16-output completion. The [six smoke launches](raw/smoke.json) are separate from [all 144 timed launches](raw/full.json).

## Latency and controls

| Phase | Input IDs | A → B, ms | Paired (B wins) | A first | B first | Blocks (B wins) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First ID | 15 | 212.7 → 205.6 | 1.029× (14/24) | 1.110× | 0.972× | 1.068× (9/12) |
| First ID | 128 | 1,133.9 → 1,053.4 | 1.104× (18/24) | 1.091× | 1.143× | 1.109× (10/12) |
| First ID | 256 | 2,570.2 → 2,230.5 | 1.084× (18/24) | 1.079× | 1.116× | 1.154× (9/12) |
| Whole request | 15 | 854.2 → 780.4 | 1.112× (14/24) | 1.172× | 1.022× | 1.096× (11/12) |
| Whole request | 128 | 1,814.5 → 1,703.1 | 1.043× (15/24) | 1.016× | 1.075× | 1.036× (7/12) |
| Whole request | 256 | 3,288.7 → 2,831.6 | 1.077× (20/24) | 1.091× | 1.077× | 1.159× (9/12) |
| Server prompt | 15 | 211.4 → 204.9 | 1.028× (14/24) | 1.133× | 0.968× | 1.076× (9/12) |
| Server prompt | 128 | 1,129.8 → 1,050.1 | 1.101× (18/24) | 1.087× | 1.143× | 1.108× (10/12) |
| Server prompt | 256 | 2,552.2 → 2,226.7 | 1.084× (18/24) | 1.079× | 1.116× | 1.154× (9/12) |
| Server generation | 15 | 618.6 → 578.0 | 1.032× (13/24) | 1.070× | 0.994× | 1.121× (9/12) |
| Server generation | 128 | 617.7 → 604.5 | 0.955× (11/24) | 0.913× | 1.105× | 0.986× (5/12) |
| Server generation | 256 | 619.7 → 604.0 | 1.073× (16/24) | 1.109× | 0.998× | 1.084× (9/12) |
| Client tail | 15 | 619.1 → 576.0 | 1.030× (14/24) | 1.069× | 0.996× | 1.128× (9/12) |
| Client tail | 128 | 615.3 → 603.0 | 0.956× (11/24) | 0.915× | 1.101× | 0.986× (5/12) |
| Client tail | 256 | 619.1 → 602.7 | 1.072× (16/24) | 1.103× | 0.994× | 1.085× (9/12) |
| Setup | 15 | 219.0 → 225.1 | 0.983× (11/24) | 0.998× | 0.973× | 1.016× (7/12) |
| Setup | 128 | 223.9 → 212.0 | 1.025× (13/24) | 0.868× | 1.329× | 1.269× (8/12) |
| Setup | 256 | 205.3 → 229.6 | 0.962× (11/24) | 0.933× | 0.962× | 1.004× (7/12) |

The first column of times shows two independent medians. The paired ratio is the median of the 24 adjacent-pair ratios at that input length. A-first and B-first use 12 pairs apiece. Each block ratio uses total A time over total B time for four launches. The block column reports the median of these 12 ratios and the number above 1.

The primary metric is client time from starting the completion request until the first returned token (First ID), including server tokenization. Each input is one deterministic log excerpt of the stated length. The client generates that input and checks its length outside the timed request. Whole request runs through the end of the stream. Client tail subtracts first-ID time from whole time within the same request. Server generation measures 15 steps after the first ID. Server prompt and client first-token clocks have different boundaries. Setup includes loading and the health check. Setup and warmup are both outside the measured request.

**Negative controls.** Neither 15-token arm logged a wide prompt tile. At both longer lengths, A and B logged the wide prompt path and only B logged a two-group split. All arms retained the same generation kernels. Movement in 15-token latency, setup and generation cannot be credited to faster split prompt products.

## Repeatability

| Phase | Input IDs | First cycle | Second cycle | Ratio MAD | Range | Median ms saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First ID | 15 | 1.032× (8/12) | 1.002× (6/12) | 0.121 | 0.720–2.447 | +6.0 |
| Whole request | 15 | 1.120× (8/12) | 1.025× (6/12) | 0.152 | 0.694–1.557 | +85.9 |
| First ID | 128 | 1.091× (9/12) | 1.105× (9/12) | 0.148 | 0.743–1.524 | +100.7 |
| Whole request | 128 | 0.998× (6/12) | 1.133× (9/12) | 0.099 | 0.803–1.309 | +74.8 |
| First ID | 256 | 1.096× (10/12) | 1.084× (8/12) | 0.107 | 0.871–1.688 | +209.9 |
| Whole request | 256 | 1.104× (11/12) | 1.064× (9/12) | 0.072 | 0.824–1.550 | +215.7 |

For each length, ABBA and BAAB blocks alternate. Each six-block cycle covers all six permutations of the three prompt lengths. The 24 pairs span two complete cycles. Ratio MAD is the median absolute deviation from the paired median. The range is the minimum through maximum pair ratio. Positive milliseconds saved favor B. All observations are retained. The pairs share one VM and do not establish behavior on other CPUs.

## What the checks establish

The run used three workers on an AMD EPYC 9V74 Linux VM. Server and prompt pools used mask `0x15` on guest CPUs 0, 2 and 4. Threads could move within that mask. Each fresh CPU server used the same executable, mapped GGUF, 4,096-token context, greedy sampling and seed 1. Prompt reuse, checkpoints and speculative decoding were off. EOS was suppressed so each request performed the same amount of work. OS file pages could remain warm.

The launcher checked all 2,304 measured IDs and 576 warmup IDs against server-side delivery traces across the 144 launches. Within each case it compared input, output and text hashes across arms. It required the prompt markers to appear after the four warmup deliveries and before the first measured ID. The archive retains per-launch delivery hashes, product names and counters, plus one set of consensus digests for each case. The offline checker validates those fields. It cannot recover the original streams, the chronological marker order or the number of internal kernel calls.

The four- and 256-token cases also matched the answer and text digests in an [earlier mapped study](../../q40-prompts/request-qwen-avx2.json). All four cases match the smoke digests. The two longer inputs matched the [profiler input hashes and top ID](../p20.json). The separate [456-position check](../large42-proof.json) covers 69,282,816 FP32 values on different inputs. These timed requests compare delivered answers and do not retain full vocabulary scores.

## Other measurements of this kernel

The [same-process profiler](../README.md) reported 1.110× (18/20) and 1.107× (19/20) for isolated warm prefill at 128 and 256 tokens. The [fresh llama-bench control](../large42-128.json) gave 0.975× (4/9) for the 128-token prompt and 0.979× (3/9) for generation. The profiler measures prompt computation in one process. The fresh control compares rates from separate launches. The server trial measures complete user requests after warmup. The three experiments use different timings and remain separate.

## Check and replay

Run the offline checks with Python 3.11 or later in this directory inside a current checkout. The [manifest](manifest.json) pins the records and earlier comparisons, and [the source list](sources.sha256) identifies the benchmark helpers, native inputs and tests. The validator recomputes the tables from the complete reports.

~~~sh
python3 -BS audit.py raw/smoke.json --smoke
python3 -BS audit.py raw/full.json --pairs 24
python3 -BS test_server.py
python3 -BS report.py
~~~

To repeat the measurements, follow the [pinned build instructions](../README.md#reproduce) for llmcpu revision `e33bf9e6df8cafbf4f774a76608bbd73a14aa5842d5b5266e07b2f502ce3b322` in a separate source copy. The instructions apply the [same candidate](../candidate.patch), build the CPU server and fetch the pinned model. Then use the commands below from that source root. Set `D` to the path of this server study. Use fresh output filenames and run one experiment at a time.

~~~bash
set -eu
D=experiments/q40-split/server
sha256sum -c "$D/sources.sha256"
server=build/linux/bin/llama-server
sha=$(sha256sum "$server" | cut -d' ' -f1)
taskset -c 0,2,4 python3 -B "$D/run.py" --repo . --server-sha "$sha" --smoke --out build/http-smoke.json
python3 -BS "$D/audit.py" build/http-smoke.json --server-sha "$sha" --smoke
taskset -c 0,2,4 python3 -B "$D/run.py" --repo . --server-sha "$sha" --pairs 24 --out build/http-full.json
python3 -BS "$D/audit.py" build/http-full.json --server-sha "$sha" --pairs 24
~~~

A rebuild can have a different executable digest. The `--server-sha` argument permits exactly that local digest. The historical validator pins the original executable and all controls. The replay driver uses the same launcher, request helper and delivery checks as the original and also verifies the source fingerprints and smoke answers. Pass `--bin-dir` for another CPU build directory or `--model` for an explicit path to the same GGUF. The AVX-512 VNNI markers and fixed CPU mask are required. Check placement and dispatch before interpreting the timing.
