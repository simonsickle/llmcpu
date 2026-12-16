# Sharing Granite expert rows across three CPU workers

The [released option](../../../DESKTOP.md#granite-on-three-avx-512-workers) uses `LLMCPU_GRANITE_ROWS=1`. The [server study](model/README.md) measures full requests, including first-token latency, after separate [native guards](native/README.md). This page reports the in-process pilot. The [separate Q6_K arithmetic trial](retained/README.md) kept the original scheduler and gained less than 1% in each layout.

The [two-worker extension](two/model/README.md) assigns four full experts per worker. Five mapped requests together ran 1.086× as fast and the intervals after their first tokens ran 1.199× as fast. The [four-worker extension](four/model/README.md) assigns two experts per worker. Its two eight-pair runs found a 1.079× and 1.090× gain after the first tokens on the same mixture of five mapped requests. The [repacked results](four/model/replication/summary.md) include a slowdown on the 128-token input in both series.

In the three-worker 64-step follow-up, the mapped median paired ratio was 1.219×. Splitting by order gave 0.807× when the reference ran first and 1.394× when the new schedule ran first. Combining each pair of opposite orders gave 1.056×. For repacked weights the median was 1.053×, with 12 wins out of 16. The [table](table.md) retains both order splits.

On the [16-step pilot](table.md), assigning contiguous groups of rows across eight selected experts completed the same work **1.087× as fast with repacked weights** and **1.080× as fast with mapped weights** by the median paired wall ratio. The candidate won 9 of 12 pairs on repacked weights and 10 of 12 on mapped weights. Both order splits favored it.

Repacked results varied considerably. The median absolute deviation of the paired ratios was 0.081. Comparing separate median rates gives only 72.22 to 73.27 steps/s, a gain of about 1.5%. The mapped rates moved from 67.27 to 72.43 steps/s. Both four-step pilot checks had wall ratios below one, with one win in two pairs. Their purpose was to test dispatch and exactness. The [raw data](raw/) retain their clocks. No default policy changed.

In the [16-step runs on subsets of the model](table.md), scheduling only the Q4_K projections gave 1.077× on mapped weights and 1.015× on repacked weights. Scheduling only the Q6_K products gave 1.000× and 1.024× respectively. The mapped Q4_K gain was strongest on the down projections at 1.076× against 1.036× for gate and up. The gate and up comparison won just six of twelve pairs. These ratios measure the entire step. The four studies overlap, so their gains cannot be added.

The [mapped pipeline experiment](pipeline/summary.md) gives one worker responsibility for an expert from the gate and up projections through the final down projection. Compared with the existing row schedule on two workers, the fused graph finished 32 replay steps **1.087× as fast** by median paired ratio, winning eight of 12 pairs. All 1,572,960 continuation scores matched the upstream reference in each arm. This measures model computation on a fixed prompt. The [prototype](pipeline/README.md) requires a separate build.

The [server build](pipeline/native/README.md) also checks whether the output can overwrite input data still in use by another worker. It keeps the ordinary row schedule for those layers. The separate graph test checks the intermediate activations and quantized bytes and exercises 13 configurations that must decline fusion.

The [first HTTP trial](pipeline/fallback/README.md) caught exactly this overlap in the final layer. In the [verified replay](pipeline/server/summary.md), every one of 187 decode steps fused layers 0 through 22. The final layer kept the ordinary operations at all 192 output positions, including the five first tokens. Default, rows-only and fused runs matched each other and the earlier mapped controls on all 9,437,760 scores per arm at both worker counts.

The [two-worker server comparison](pipeline/server/summary.md#2-cpu-workers) favored the existing row schedule. Across five requests the median total rose from 4.903 to 5.086 seconds with fusion. The median paired ratio was 0.962× and only three of eight pairs finished sooner. Including startup and the intervals between requests gave 0.972×. The earlier gain on a fixed sequence of replay steps did not carry over to this request mix.

## What the experiment measures

A GNU linker [wrapper](measure.inc) intercepts `llmcpu_direct_experts` only during one-input continuations. A forwards that call to the original implementation. B handles the selected products with [the experimental scheduler](strips.hpp). Both use the same CPU model, thread pool, numerical kernels and prompt state within one process. The [mapped and repacked call sites](../../../src/desktop/CMakeLists.txt) run before the ordinary expert dispatch. The [original direct route](../../../src/desktop/dispatch.cpp) requires as many selected experts as workers. Granite selects eight of 32 experts, while this experiment uses three workers.

Each token requires 48 Q4_K gate and up projections, 12 Q4_K down projections and 12 Q6_K down projections across 24 layers. The alternative sorts eight expert IDs, retains each original output rank and divides the total rows into contiguous ranges aligned to 16 rows. Two worker boundaries fall inside experts, giving ten pieces per projection. Each worker quantizes its own activation. Gate and up products reuse the same activation across their pieces. Down products have a separate activation per rank. The changed schedule therefore also changes where quantization and synchronization occur. This test cannot isolate those costs from row assignment.

With scope `all`, each candidate step covers 216 worker calls, 720 pieces, 393,216 rows and 384 activation conversions. `q4` targets all 60 Q4_K products, `q6` targets 12 Q6_K down products, `gate` targets the 48 Q4_K gate and up products, and `down4` targets 12 Q4_K down products. Subset timings cover the full model step. Their effects may overlap and cannot be added together.

Each process maps the same [Granite 3.0 1B A400M Instruct Q4_K_M GGUF](https://huggingface.co/bartowski/granite-3.0-1b-a400m-instruct-GGUF/tree/0e1c3cecaa6e49ac0721be91ef441ec72eae62d4). `repack` enables the extra CPU buffer type for Q4_K. Q6_K remains in its original layout. The driver requires AVX-512 VNNI support, three workers with strict CPU affinity to 0, 2 and 4, polling 50 and zero GPU layers. It checks actual expert types, shapes, layout selection and worker counters. The two Q4_K GEMV markers distinguish the layouts. Both require the AVX-512 VNNI Q6_K dot product and Q8_K quantization markers. Markers describe paths observed in a process. Worker counts track the intercepted projections.

## Accuracy and timing

The [native trial](pilot.inc) prefills a 128-token suffix of a synthetic database log once, requesting the last output vector. A warm-up records its raw greedy continuation and full FP32 result for each step. Each trial removes just the suffix from the KV cache and replays those IDs in order. The first greedy ID comes from the prompt and the last ID predicts the next step. For 16 steps, the reference contains 17 IDs and 786,480 continuation scores. Every subsequent pass, including a B warm-up, must match every score byte for its layout. Both layouts produced the same 17 IDs in the pilot, but the prompt and continuation score digests differ between layouts. This comparison uses the original scheduler in the same binary as its reference.

The wall and process CPU clocks cover `llama_process` through `llama_synchronize`, summed across steps. Batch preparation, cache rewind, hashing, score checks, model loading, prompt work and text delivery lie outside these intervals. Process CPU time includes polling. The optional run-queue counters, page faults and context switches cover the wider replay loop. The candidate incurs its coverage counters within the timed calls. Each trial group alternates between ABBA and BAAB. The [results table](table.md) reports adjacent-pair medians, order splits and four-trial ratios of total A time to total B time. These are warm replay measurements for one fixed prompt on an AMD EPYC 9V74 Linux VM. They do not measure request latency or statistical generality across workloads.

## Verify the archive

The [build manifest](build.json) identifies the GGUF, four static libraries, executable, generated C++ and its input files. The [launcher](study.py) composes the C++ with pinned parts of the [existing profiler](../q40-split/profile.cpp) and uses its [paired calculations](../q40-split/experiment.py). Python 3.11 or later suffices for the offline checks. They verify archived hashes, typed settings, dispatch markers, sample order, counts, timings and console transcripts. Regenerating the underlying float values requires a live replay.

~~~bash
d=results/desktop/granite-routing
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/study.py" selftest
python3 -BS "$d/results.py"
python3 -BS "$d/test_results.py"
~~~

Use `results.py --add` with original JSON paths and their adjacent same-stem logs to append further captures. The program does not replace an existing recording. `--complete` requires four initial files and ten additional reports, with a 64-step run and four individual product scopes per layout.

## Repeat on Linux

Use Linux x86-64 with AVX-512 VNNI, CPU IDs 0, 2 and 4 available, GCC 14.2, GNU ld, OpenSSL development headers and the [desktop build tools](../../../DESKTOP.md#linux-x86-64). The recorded binary linked the CPU libraries from the prefix-block build. The following uses the corresponding release source. The launcher and its three C++ files come from the current checkout. Use fresh paths for each run. A new build can have different hashes. Use `study.py check` for its reports.

~~~bash
set -euo pipefail
d=results/desktop/granite-routing
base=25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178
work=$(mktemp -d)
src="$work/src"
mkdir -p "$src/$d"
git archive "$base" scripts src/desktop tests results/desktop/q40-split/{profile.cpp,experiment.py} \
    | tar -x -C "$src"
cp "$d"/{study.py,measure.inc,pilot.inc,strips.hpp} "$src/$d/"
cd "$src"
bash scripts/build_desktop.sh
python3 scripts/fetch_desktop.py granite-moe
python3 -BS "$d/study.py" build
run=(taskset -c 0,2,4 python3 -BuS "$d/study.py" run)
for w in repack mapped
do
    "${run[@]}" --weights "$w" --steps 4 --pairs 2 --out "$work/decode54-smoke-$w.json"
    "${run[@]}" --weights "$w" --steps 16 --pairs 12 --out "$work/decode54-$w.json"
done
for report in "$work"/decode54-*.json
do
    python3 -BS "$d/study.py" check "$report"
done
~~~

For the longer continuation, use `--steps 64 --pairs 16`. To test one product group at a time, use `--steps 16 --pairs 12` and pass `--scope q4`, `--scope q6`, `--scope gate` or `--scope down4`.
