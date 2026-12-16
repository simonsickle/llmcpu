# Pairing the four queries that share each Qwen3 4B KV head

[Native record](build.json) · [Source change](release.patch.gz) · [Worker logs](native.json.gz) · [Two versus four heads](../quad/summary.md) · [Earlier comparisons](../summary.md)

Qwen3 4B Instruct 2507 has 32 query heads and eight key/value heads per layer. For each KV head, two consecutive pairs now share conversions within each pair. The second pair revisits the same key and value rows. The kernels, accumulation order, scratch allocations and final worker reduction are unchanged.

The [earlier replay](../summary.md) found an advantage over ordinary single-head attention at long prefixes. The same AVX-512 arithmetic did lose to **already grouped** F16C at the two longer lengths. A separate [four-head kernel](../quad/README.md) often beat ordinary attention but beat the pair kernel in only seven of twelve trials at each length. The smaller change here reuses the pair kernel.

## When the change applies

Set `LLMCPU_KV512=1` before launching. For the 32/8 layout the selector requires **three workers**, a single query position, FP16 keys and values, 128 coordinates, a qualifying mask at position 2,049 and at most 4,096 columns including padding. `LLMCPU_KV512_PREFETCH=1` can fetch rows eight positions ahead for two 2,048-byte strides. `LLMCPU_KV512_LONG=1` keeps its earlier meaning for 16/8 only. Explicit grouped attention keeps its own path. Hardware, OS and compiler requirements match the [preceding build](../../avx512/windows-paired/README.md).

The additional trace line `llmcpu paired KV four queries AVX-512` marks the first time the process takes this route. It counts neither subsequent uses nor speed.

## Native evidence

A worker produces a maximum, a denominator and 128 value accumulators for each query head. The tests compare the bytes of the complete partial buffer after every worker, including untouched regions. The reference calls the original b13171 helper. The tests cover the lower and upper length boundaries, fully masked and partly masked splits, signed zero and finite masks, different key and value strides, one through five workers, and unsupported head counts. Masked interior rows in the stride test contain NaNs.

| Operator | Extra isolated processes | New chunks matched | Selected | Earlier 16-head chunks matched |
| --- | ---: | ---: | ---: | ---: |
| Normal GCC | 16 | 840 | 63 | 1,650 |
| Linux caller with the Windows x64 object | 16 | 840 | 63 | 1,650 |
| Restricted AVX2 | 16 | 840 | 0 | 1,650 |

The [Windows object test](../../avx512/windows-paired/README.md) describes the ABI conversion. All these executions used Linux. The recorded server uses the normal GCC path. The extra tests do not establish Windows speed or model quality.

## Check the archive

From the repository root with Python 3.11 or newer and GNU patch, run the following. No weights are needed.

~~~bash
d=results/desktop/kv-wide/four
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/check.py"
~~~

## Repeat the native comparisons

Use the [previous build instructions](../../avx512/windows-paired/README.md#reproduce-on-linux) through both control builds, keeping `prior`, `s` and `work`. Use a fresh pair of compiler and output directories for this change. The example builds another set of test libraries using the same dependencies, compiler and earlier unmodified archives. Use the repository root as the working directory.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/four"
w="$PWD/results/desktop/avx512/windows-paired"
repo="$work/four-src"
mkdir "$repo"
cp -a "$s"/{src,scripts,tests,examples,README.md,DESKTOP.md,llmcpu.ps1,Makefile} "$repo/"
gzip -dc "$d/release.patch.gz" | patch -d "$repo" -p1 -F0 --batch --forward -s
python3 -BS "$d/check.py" --source "$repo"
cmake -S "$repo/src/desktop" -B "$repo/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA="$PWD/.deps/llama.cpp" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
mkdir "$work/four-tools"
cp "$w"/{run-dispatch.sh,dispatch.py} "$d/after.sha256" "$work/four-tools/"
bash "$work/four-tools/run-dispatch.sh" "$repo" "$prior" "$repo/build/linux" \
    "$work/direct/external.o" "$work/four-libs"
for mode in normal external restricted; do
    layout=wide
    if [[ "$mode" == restricted ]]; then layout=restricted; fi
    bash "$d/guard.sh" "$repo" "$work/four-libs/$mode" "$work/test-$mode" "$layout"
done
~~~

For the two exact control links and replacement libraries, continue with the prior [server link instructions](../../avx512/windows-paired/README.md#reproduce-on-linux). Use the new archives for the last link command.

~~~bash
python3 -BS "$w/relink.py" "$work/original/src/build/linux" "$prior/build/linux" \
    "$work/four-libs" "$work/four-servers"
mkdir -p "$repo/build/linux/bin"
cp "$work/four-servers/normal/bin/llama-server" "$repo/build/linux/bin/"
~~~

To make an independent build from scratch, use `cmake --build "$repo/build/linux" --target check-kquants llama-server --parallel 1` before copying any server. File paths, link layouts and toolchains can affect binary hashes.
