# Reusing three MXFP4 weight rows across sixteen inputs

**Keep the existing AVX-512 panel for now.** The [prototype](triple.inc) won 45 of 48 pairs when the inputs and weights repeated. It won 22 of 48 when they changed. In the latter group, the median of the paired speed ratios was 0.9870× and the geometric mean was 0.9244×. The [table](summary.md) splits both workloads by geometry and launch order. The [raw intervals](pairs.tsv) include all outliers.

An expert can receive many prompt positions. The [mapped kernel](../../../../src/desktop/mxrows_512.inc) handles eight at a time, so sixteen positions require two visits to the same weights. This [candidate](triple.hpp) prepares both sets of inputs up front. It decodes three rows of weights into a packet and uses it for both sets before moving on. Each set uses 24 ZMM accumulators. The four-byte groups and even and odd blocks keep the original floating-point accumulation order. The final packet can repeat up to two rows, storing only the missing outputs.

At width 2,880 the original needs 48,960 bytes of temporary storage, reused for the second call. Two panels and a weight packet need 107,640 bytes, within the existing 147,456-byte allowance. The larger footprint can offset the savings from decoding a row once. This is a synthetic single-worker test with GPT-OSS dimensions. It measures neither model throughput nor expert reuse between requests.

## Checks and measurements

The [probe](probe.cpp) ran on logical CPU 1 of an AMD EPYC 9V74 Linux VM with AVX-512 VNNI. It linked the same GGML libraries as the [recorded desktop build](../../batching/prefix-blocks/interleaved/README.md). The [build log](build.log) includes 240 guarded cases, checks of the intermediate layouts and 387,072 bitwise FP32 comparisons against the GGML dot product across both implementations. A signed −128 in any input must decline the operation before storing outputs. Six additional processes checked disabled modes.

Each of the eight cases has twelve pairs, six starting with each implementation. Each timed interval visits 512 strips of 64 or 128 rows. One bank repeats the same weights and inputs. With 512 banks, every visit in an interval gets distinct inputs and weights, totaling 50,135,040 or 100,270,080 weight bytes. Input rows are permuted, either adjacent in storage or four row widths apart. The clock includes panel preparation and output stores. The probe checked the final output of each bank after warmup and after every timed interval, for 81,948,672 FP32 comparisons plus padding checks. Repeated visits to the same bank overwrite earlier results.

A ratio above one favors the prototype. MAD is the median absolute deviation of the paired ratios. The [rule set before timing](summarize.py) required the geometric mean of the 48 streaming ratios to exceed 1.03, both streaming order medians to exceed one, at least 32 streaming wins and all eight case medians to reach 0.97. The prototype failed all four conditions. The runtime is unchanged.

## Verify the archive

Use Python 3.11 or newer from the repository root. The archive includes source and binary hashes. Executables and object files are omitted.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
python3 -BS "$d/test_summary.py"
python3 -BS "$d/summarize.py" "$d/time" --native "$d/native" | cmp - "$d/summary.md"
python3 -BS "$d/summarize.py" "$d/time" --native "$d/native" --tsv | cmp - "$d/pairs.tsv"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../DESKTOP.md#linux-x86-64) and the [pinned b13171 checkout](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa) under `.deps/llama.cpp`. No GGUF is needed. Run with an otherwise idle AVX-512 VNNI CPU. Change the affinity if CPU 1 is unavailable. The scripts require fresh output directories. Compiler, path and platform differences may change the binary hashes.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/mxfp4-panel/triple"
prior="$PWD/results/desktop/batching/prefix-blocks/interleaved"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$prior/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
gzip -dc "$prior/release.patch.gz" >"$w/release.patch"
git -C "$s" apply --no-index --whitespace=error-all "$w/release.patch"
(cd "$s" && sha256sum --quiet -c "$prior/source.sha256" "$d/native/source.sha256" "$d/native/includes.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server fit-screen
cd "$s"
taskset -c 1 bash "$d/build.sh" "$w/native"
taskset -c 1 bash "$d/sweep.sh" "$w/native" "$w/time"
~~~
