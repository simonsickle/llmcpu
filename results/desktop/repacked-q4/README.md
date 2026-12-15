# Two streams for CPU-repacked Q4_K generation

A three-worker AVX-512 VNNI test on an AMD EPYC 9V74 Linux VM processed two strips of eight output rows together. The [confirmation trial](tables.md#confirm) improved median paired graph speed by **8.8% to 13.0% across four rotating matrix shapes**, winning 85 of 96 pairs. With a single reused matrix the gains were 20.8% to 23.5%, with 91 of 96 pairs faster. The raw graph measurements and launcher controls are [available offline](tables.md).

The benchmark uses ordinary b13171 CPU_REPACK Q4_Kx8 storage. [Mapped Q4_K](../mapped-q4.md) uses different arithmetic. Keep the weight layout fixed when checking outputs. The [Qwen3 4B profile](../avx512/profiles/qwen3-4b-cpu.json) attributed 64.9% of its profiled decode interval to Q4_K. A change to one kernel only affects part of an entire request. Synthetic graph measurements leave out model loading, the rest of the transformer, generation control and client overhead.

## Full-model checks

On [qwen2.5-1.5b](scores-qwen2.5-1.5b.json), both repacked arms agreed with the independent checker on **69,282,816 scores** in the fixed fixture and **2,430,976 scores** in the separate single-step exercise. Both tests also matched the input and maximum token IDs.

The [matched generation runs](timing-qwen2.5-1.5b.json) used 32 generated IDs. Median throughput was 27.99 tokens/s with the previous kernel and 29.58 with two streams. The median paired ratio was **1.113×**, with 7/8 faster pairs. The ratio was 1.108× in control-first pairs and 1.117× in candidate-first pairs. The four-process block ratio was 1.074× (3/4 faster blocks).

On [qwen3-4b](scores-qwen3-4b.json), both repacked arms agreed with the independent checker on **69,282,816 scores** in the fixed fixture and **2,430,976 scores** in the separate single-step exercise. Both tests also matched the input and maximum token IDs.

The [matched generation runs](timing-qwen3-4b.json) used 32 generated IDs. Median throughput was 14.00 tokens/s with the previous kernel and 14.23 with two streams. The median paired ratio was **0.997×**, with 3/8 faster pairs. The ratio was 0.997× in control-first pairs and 0.989× in candidate-first pairs. The four-process block ratio was 1.004× (2/4 faster blocks).

These checks apply to the recorded files, software and host. Throughput appears only for completed timing records.

## What the kernels compute

Each Q4_Kx8 block occupies 1,152 bytes. It contains eight FP16 scales followed by eight FP16 minimum scales, 96 bytes of compressed group coefficients, then 1,024 bytes of nibble codes. A single Q8_K activation block supplies 256 signed bytes, a scale and sixteen partial sums. The two new variants keep the ordinary storage and need no auxiliary weight file.

1. The [original kernel](../../../src/desktop/kquants_vl.S) projects eight rows. Each output accumulates a scaled integer dot and a separately scaled minimum correction through all 256-value blocks. The subtraction happens after the last block.
2. The [single-stream variant](q4gemv.S) decodes four 12-byte headers per register. Dword permutes arrange fields in four 128-bit lanes. Each lane holds four scales and four minimum coefficients for each of two consecutive 32-value groups. The two 64-byte reads from offsets 32 and 80 stay inside the block.
3. The two-stream variant divides a worker’s output strip in half and visits the same block in two disjoint x8 groups. One broadcast of each activation serves both. This preserves every row’s order of accumulation. A final odd group uses one stream.

Each `vpdpbusd` lane accumulates 16 values in a 32-value group. The dot's magnitude is at most 16 × 15 × 128 = 30,720. The upper nibble still carries its factor of 16. Shifting that result left by 12 places its signed value in the high 16-bit word. A word blend pairs this with the low-nibble dot. Scale products sum to at most 256 × 15 × 128 × 63 = 30,965,760 in magnitude and fit into signed 32-bit integers. Both halves of a row combine before conversion to FP32. The two original FMA chains and final subtraction stay intact.

## Controls

The first run used 12 balanced rounds and 24 measurements per arm per shape. A separate confirmation used 24 rounds and 48 measurements with the same executable. Every six rounds cover all six arm orders. A persistent GGML pool binds three workers to guest CPUs 0, 2 and 4. One bank repeats the same matrix. Eight banks cycle 59.06 MiB of weights in each Qwen2.5 shape or 106.88 MiB in each Qwen3 shape. Cache residency and actual DRAM bandwidth were not instrumented.

The [checker and benchmark](bench.cpp) first compare the original kernel and both alternative kernels directly with the linked `stock_q4k` implementation. Each run covers 4,563 comparisons and 424,008 FP32 outputs across 13 widths, 13 strip lengths and nine data patterns. Cases include signed byte limits, maximal group scales, signed zeros, odd tile counts and unaligned inputs. The aligned buffers end immediately before inaccessible pages.

For each graph, b13171 repacks deterministic synthetic Q4_K weights and quantizes an F32 activation. The preflight checks that the real GEMV dispatcher handled all output rows. The linker redirects only this benchmark's GEMV symbol. Each timed arm calls its own low-level kernel. The timer covers `ggml_graph_compute`, including activation quantization and worker scheduling. The stock reference uses the same activation quantizer and repacked weights. Every timed output and every warmup must agree byte for byte. Together these runs checked 241,145,856 graph outputs, counting repeated positions and warmups. Descriptive win counts share the same machine and data.

## Integration checks

The [integration record](native.json) lists the Linux binary hashes, compiler, CPU dispatch features, selected test output and SHA-256 of each original text log. The test build used the source at `800ef18` with the [candidate patch](candidate.patch). The [guarded checker](bridge.cpp) also passed against that integrated build. Its first alternative calls the transformed x8 assembly directly. Its second goes through the new dispatcher, including odd tails. The disabled and enabled kernel checks both agreed with stock on signed extremes and guarded outputs. With AVX-512 and VNNI disabled, the AVX2 test passed and the x16 marker was absent.

The [Win64 bridge](../../../scripts/check_win64_abi.py) detected a deliberately corrupted XMM6 register and reached the x16 product under AVX-512 dispatch. It entered 271 of 476 wrappers in that pass. The other passes covered 256-bit VNNI, AVX2 and stock dispatch. Zig assembled both x86-64 Windows objects and the selected C++ units cross-compiled. These tests ran on Linux. They do not cover native Windows execution or exception handling.

## Verify stored evidence

Use Python 3.11 or newer from this directory. The [manifest](manifest.json) records source, launcher, input and report hashes. These checks recompute the archive tables and rejection cases without compiling anything.

~~~sh
python3 -BS validate.py
python3 -BS test_validate.py
~~~

## Repeat the graph study

Use an x86-64 Linux checkout with AVX-512 F, BW, DQ, VL and VNNI. The [Linux build](../../../DESKTOP.md#linux-x86-64) supplies the b13171 static archives in `build/linux/llama/ggml/src`. The source kernels in [q4gemv.S](q4gemv.S) use the SysV calling convention. The launcher uses CPU 2 for guarded checks and 0, 2, 4 for the pool. Use an otherwise idle machine and fresh output names. The scripts write the test executable and a small object into the current directory.

~~~sh
taskset -c 2 bash build.sh
bash run.sh new-pilot 12 24
bash run.sh new-confirm 24 48
python3 -BS audit.py new-confirm 24 48
~~~

## Repeat the model checks

The [experimental integration](candidate.patch) targets the llmcpu sources at revision `800ef18`. Use a disposable source copy containing the pinned llama.cpp b13171 checkout. The production-shaped entry points use the repository's existing assembly ABI macros. C++ selects an x8 tail when the strip has an odd number of groups. The change only activates with `LLMCPU_Q4_REPACK_GEMV=1` and an eligible repacked AVX-512 VNNI path. Leave this variable unset to retain the previous dispatch. A standalone assembly test cannot validate the Windows loader or exception handling.

Set `R` to this evidence directory before changing to the separate source copy. Have the public GGUFs installed and the [independent b13171 checker](../mxfp4.md#reproduce) in `build/upstream/bin`. If the integration is already present in your checkout, omit the patch step. The `model.py` harness uses the repository’s benchmark helpers.

~~~sh
R=$PWD
cd "$SRC"
patch --batch --forward --fuzz=0 -p1 < "$R/candidate.patch"
cmake -S src/desktop -B build/repacked-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/repacked-q4 --target llama-bench check-desktop-logits check-kquants --parallel 3
LLMCPU_Q4_REPACK_GEMV=1 LLMCPU_TRACE=1 build/repacked-q4/bin/check-kquants
bash "$R/relink.sh" build/repacked-q4/llama/ggml/src
for alias in qwen2.5-1.5b qwen3-4b; do
    taskset -c 0,2,4 python3 -B "$R/model.py" "$alias" --bin-dir build/repacked-q4/bin \
        --reference-dir build/upstream/bin --scores --out "new-$alias.json"
    taskset -c 0,2,4 python3 -B "$R/model.py" "$alias" --bin-dir build/repacked-q4/bin \
        --reference-dir build/upstream/bin --proof "new-$alias.json" --rounds 8 --repeats 3 \
        --out "new-timing-$alias.json"
done
~~~

The [score gate](model.py) first compares the unmodified checker, the previous kernel and the opt-in kernel. Each arm must match the input ID, maximum ID and full FP32 score digests. Separate exercises cover the 456-position fixture and sixteen singleton continuations of a fixed 32-token prefix. The second exercise also compares the prefix IDs. Timing refuses a stale model, changed binary or failed proof. The timed `llama-bench` launches use synthetic generation from depth zero. They require the AVX-512 marker during warmup, disable GPU layers, discard the first measured repetition and retain all recorded durations. Consecutive pairs form alternating ABBA and BAAB blocks. A paired gain divides the control’s median time by the candidate’s median time for the same generation length. Reported throughput excludes setup and sampling.
