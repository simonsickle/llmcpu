# Check a fresh Linux build against the Q8 vocabulary proofs

The [original linker](../build.sh) expects four specific static archives. A fresh compilation can change their hashes. This optional check keeps the measured files intact and compares a newly linked probe with the two original **score** reports. It collects no timings.

The [published source baseline](../../activation-reuse/receipt.json) identifies the 119-file `src/desktop` tree at `522acd6`. The checker recomputes that tree ID, verifies the [source hashes](../source.sha256), requires clean llama.cpp b13171 sources and checks the Release, CPU and reference settings in both CMake caches. Use fresh build directories. A hash identifies the bytes of a preexisting library but cannot establish how it was compiled.

## Repeat the checks

Use Linux x86-64 with AVX-512 VNNI and VL, available CPUs 0, 1, 2 and 4, Python 3.11+, GNU C++, binutils, OpenSSL development headers, CMake 3.24+ and Ninja. The original proof used one non-NUMA CPU configuration. Prepare the desired [model files](../../../../../DESKTOP.md) under `models/` first. Either model can be checked separately. The replay checks its entire GGUF hash and requires sufficient memory for the model and its scores.

Run from the repository root on a filesystem that permits executables.

~~~bash
set -euo pipefail
repo=$PWD
d="$repo/results/desktop/q8-rows/head-queue"
r="$d/rebuild"
base=522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384
(cd "$r" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS "$r/test_rebuild.py"
mkdir -p local-runs
work=$(mktemp -d "$repo/local-runs/q8recheck.XXXXXX")
src="$work/source"
out="$work/proof"
mkdir -p "$src/.deps"
git archive "$base" src/desktop tests | tar -x -C "$src"
ln -s "$repo/models" "$src/models"
cd "$src"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
sha256sum -c "$d/source.sha256"
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF -DLLMCPU_TEST_AVX2_ONLY=OFF
cmake -S src/desktop -B build/upstream -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_REFERENCE_ONLY=ON
for target in linux upstream
do
    cmake --build "build/$target" --target check-desktop-logits --parallel 3
done

taskset -c 1 python3 -BS "$r/rebuild.py" link "$out"
for model in qwen3-0.6b gpt-oss-20b
do
    taskset -c 0,2,4 python3 -BS "$r/rebuild.py" check "$out" "$model"
    python3 -BS "$r/rebuild.py" audit "$out" "$model"
done
~~~

## What may differ

`link` writes an isolated driver under `$out`. It regenerates `static.sha256` from the four local archives. A copy of `run.py` changes only two literal hashes, for that list and the local reference executable. The native probe, linker, source list and prior evidence remain byte-identical. The original linker checks both wrapper symbols and runs all eleven guard processes. `runtime.json` binds the resulting executable, local checker, libraries, driver and guard hashes.

`check` rechecks this identity before and after the local driver captures a fresh report and console log. The native run must still match the local upstream replay byte for byte. The report must then match the archived report in every field except the newly bound build identities. This includes the prefix, all five trials’ 25 winning IDs and FP32 vector hashes, the 24-step upstream packet hash, ABBA ticket counts, worker assignments and dispatch event order. Even a change in diagnostic order or CPU encoding fails this strict comparison.

`audit` checks a completed report again using the source and linked files. It requires neither model access nor another inference run. Keep `$src` and `$out` together. These checks establish agreement on this particular token history and CPU path. They do not reproduce the published timing measurements.
