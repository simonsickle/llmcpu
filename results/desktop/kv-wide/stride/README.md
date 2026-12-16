# Visiting attention cache rows one block at a time

[Measurements](summary.md) · [Raw intervals](raw/time.log) · [Native comparison](native/bench.cpp) · [Validation](archive.py)

This experiment asks whether the [released Qwen3 0.6B kernels](../../../../src/desktop/kv512.inc) benefit from visiting all eight KV heads of 48 successive positions before advancing to the next 48. It measures the partial outputs of split attention on one Linux CPU. Each of three worker chunks runs serially. It excludes the cross-worker reduction, other model operators, model weights and server. The build uses AVX-512 for the two inner loops.

## What changes

With 128 FP16 coordinates and eight KV heads, a complete key row occupies 2,048 bytes. A value row has the same size. For 3,584 visible positions and 28 layers the stored keys and values total 392 MiB. Each pair of query heads shares the conversion of one 256-byte slice of a key row and one of a value row.

The [original implementation](../../../../src/desktop/grouped_attention.inc) finishes one pair of query heads before visiting the next. At 3,840 padded positions across three equal 1,280-position chunks, one full worker range spans 640 aligned 4 KiB pages for keys and another 640 for values. The next pair starts back on the first page. At 48 positions, all heads together span 192 KiB. The aligned case covers 48 pages, the unaligned case up to 50. Finishing all pairs within that smaller range could improve locality. These address counts give no direct measurement of cache misses, memory reads or page walks.

| ID | Policy | Loop order |
| --- | --- | --- |
| 0 | Original | Run the current wide grouped helper with its ordinary mask and softmax loop |
| 1 | Heads | Check the mask once, finish a pair of query heads over the whole worker range, then advance to the next pair |
| 2 | Blocks | Check the mask once, finish all pairs for one block, then advance to the next block |

The [source generator](native/prepare.py) verifies the two production source hashes and extracts the grouped helper definitions. It inserts the two experimental choices after the ordinary tensor checks. The Heads and Blocks choices call a single [48-row procedure](native/tiles.inc). All three modes call the same production AVX-512 score and value functions. The experiment retains key order within each head, the original block boundaries, online maxima, scalar exponential calls, denominator recurrence and partial layout.

Both experimental choices keep 8,320 bytes of active FP32 state across the eight pairs, with 384 additional bytes of structure padding. They reserve 8 KiB for copying noncontiguous query rows on the stack. Contiguous queries use the original data. One scan per worker accepts positive-zero masks followed only by negative infinities, including a fully masked tail chunk. A hole, negative zero or finite mask bias makes the candidate decline. The guard checks these cases against the original helper separately.

Comparing Original to Heads measures the combined effects of narrower assumptions, one mask check, extra state and surrounding code generation. Comparing Heads to Blocks isolates the change of loop order. Comparing Original to Blocks tests the combined idea. Neither experiment changes server dispatch.

## Data and interpretation

The [native guard](native/bench.cpp) compares 74,880 FP32 values per policy across 36 chunks in twelve cases. It covers NaN storage in padded rows, empty chunks, changing maxima, ties, signed zero and a padded query stride. It checks 14 declines and the [build script](native/build.sh) runs nine separate disabled configurations. Every timing run repeats the numerical checks first.

The timed inputs contain deterministic finite values with NaNs in the padded KV rows. Each interval covers eight distinct synthetic layers. Each policy gets one warmup interval. All six permutations then run twice, in reversed order within each group on the second pass. Each policy occupies each place four times. Outside the clock the test compares every partial and sentinel byte to a fresh baseline. The log records successful verification and both clocks for every interval. It omits the individual FP32 arrays.

Use elapsed time as the primary endpoint. The screening rule for a full model trial requires the candidate to win at least 9 of 12 rotations over Original with both order splits above one on 3,585 visible positions and no clear regression at 2,049. A complete model trial would also need live dispatch, full vocabulary checks and real generation times.

## Offline checks

Run from this directory with Python 3.11 or newer. No model or compiled program is needed. The archive verifies the native sources against the exact build receipts and independently checks the capture structure, timing order, CPU identity, all summary fields and the original reporting script.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS archive.py
python3 -BS test_archive.py
python3 -BS native/report.py raw/time.log
~~~

The [operator inputs](receipts/inputs.sha256), [static libraries](receipts/static.sha256), [benchmark drivers](receipts/drivers.sha256), [compiled outputs](receipts/binary.sha256), [compiler version](receipts/compiler.log.gz) and [guard transcripts](receipts/guards.sha256) identify the original experiment. The compiled objects and libraries are omitted. Supply the original repository root to `archive.py --repo PATH` to validate the actual headers and static archives, and the original build directory to `--build PATH` to check the executable and disassembly. The one-time collector uses `--add LOG --drivers DRIVER_DIR --build BUILD_DIR --repo ROOT` in a directory containing only the documentation and two archive scripts. It refuses replacement captures.

## Fresh native replay

Use Linux x86-64 with AVX-512 VNNI, GCC and GNU binutils. Start at the repository root. The recorded build used the KV helper source from revision `3a4a11c`, ggml from llama.cpp b13171 and the earlier study's [library build](../workers/README.md#rebuild-and-replay). The native code in this directory needs no downloaded model.

The script checks the static library hashes before linking. For an independent build, use a disposable export of the historical source, build the CPU libraries there and record their local hashes in that export only. Keep the original receipts and use the standalone reporting script for a fresh run. The following commands use fresh temporary paths and assume CPUs 0 and 1 are available. Choose an executable directory with space for compilation and close competing workloads before timing.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/stride/native"
work=$(mktemp -d)
git archive 3a4a11c src tests scripts | tar -x -C "$work"
cd "$work"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
test "$(git -C .deps/llama.cpp rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target llama-server --parallel 3
p=results/desktop/kv-wide/probe
mkdir -p "$p"
lib=build/linux/llama
sha256sum "$lib/src/libllama.a" "$lib/ggml/src/libggml-cpu.a" \
    "$lib/ggml/src/libggml.a" "$lib/ggml/src/libggml-base.a" > "$p/static.sha256"
o="$work/replay"
taskset -c 1 bash "$d/build.sh" "$o"
env -i PATH="$PATH" LLMCPU_KV512=1 LLMCPU_STOCK=0 LLMCPU_AVX512=512 \
    taskset -c 0 "$o/bench" --time >"$o/time.log"
python3 -BS "$d/report.py" "$o/time.log"
(cd "$o" && sha256sum -c --quiet binary.sha256 guards.sha256)
(cd "$d" && sha256sum -c --quiet -) <"$o/drivers.sha256"
~~~
