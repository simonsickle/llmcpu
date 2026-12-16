# Qwen3 4B paired KV traversal

[Source patch](release.patch.gz) · [Native build record](build.json) · [Logs](native.json.gz) · [Paired baseline](../README.md)

Qwen3 4B has four queries per KV head. The [earlier pair kernel](../README.md) works on two at a time, so the second pair revisits the same rows after a complete worker range. This experiment finishes both pairs on up to 48 visible positions before advancing. Its purpose is to shorten the interval between reads of the same bytes.

A 128-coordinate FP16 key occupies 256 bytes. With 1,280 positions per worker, the first traversal consumes 320 KiB each of key and value data per KV head. A 48-position block contains 12 KiB of keys and 12 KiB of values. Both traversals still execute the same number of loads. These sizes describe useful data and do not predict cache misses.

Set `LLMCPU_KV512=1` and `LLMCPU_KV512_INTERLEAVE=1` in the patched build to request the new traversal. It applies only after the original 32/8 selector has succeeded. The first pair honors `LLMCPU_KV512_PREFETCH=1` at the supported strides. The second pair immediately reuses the same rows with no additional hints. Separate 40-byte step records preserve the rescaling flags for each pair. The scratch arrays for steps and scores grow by 2,304 bytes per active worker. The order of operations for every output stays the same.

## Reference checks

The new [test driver](guard.sh) checks exact partial buffers and dispatch markers. It covers different head counts, visibility boundaries, masked holes, nonstandard strides, one through five workers and disabled or malformed settings. It runs the 16-head and longer-context paths with interleaving requested to confirm that they keep their earlier behavior.

| Linux operator | New checks | Paired selections | Interleaved selections | Replayed earlier checks |
| --- | ---: | ---: | ---: | ---: |
| GCC | 1,350 | 225 | 63 | 2,490 |
| GCC calling the Windows x64 kernels | 1,350 | 225 | 63 | 2,490 |
| Restricted AVX2 | 1,350 | 0 | 0 | 2,490 |

The interleaved count is a subset of paired selections. The combined 174 process runs matched 11,520 worker chunks. The [external object method](../../../avx512/windows-paired/README.md) executes the original Windows instructions on Linux. No Windows timing is implied.

The first collection command checked two repository-relative source paths from the output directory and stopped. Checking from the repository root verified both digests and all 58 normal-build logs. The other two builds used the corrected directory. The archive preserves both console transcripts in order.

## Repeat

Run these from the repository root. Verification needs Python 3.11 or newer and GNU patch.

~~~bash
d=results/desktop/kv-wide/four/tiles
python3 -BS "$d/check.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

To compile the ordinary Linux variant, first recover the [previous source export](../README.md#repeat-the-native-comparisons) and its `repo` and `work` variables. Keep the original b13171 dependency.

~~~bash
set -euo pipefail
src="$work/interleaved"
mkdir "$src"
cp -a "$repo"/{src,scripts,tests,examples,README.md,DESKTOP.md,llmcpu.ps1,Makefile} "$src/"
gzip -dc "$d/release.patch.gz" | patch -d "$src" -p1 -F0 --batch --forward -s
python3 -BS "$d/check.py" --source "$src"
cmake -S "$src/src/desktop" -B "$src/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA="$PWD/.deps/llama.cpp" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$src/build/linux" --target check-kquants llama-server --parallel 1
env -i PATH="$PATH" LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1 LLMCPU_KV512_LONG=1 \
    LLMCPU_KV512_INTERLEAVE=1 "$src/build/linux/bin/check-kquants"
bash "$d/guard.sh" "$src" "$src/build/linux" "$work/interleave-check" wide
~~~

For the three archived operator comparisons, use the earlier library method. Retain `prior`, `work`, `w` and the two control builds from [the previous checks](../README.md). Recreated binary digests can differ with toolchains and paths.

~~~bash
mkdir "$work/tile-tools"
cp "$w"/{run-dispatch.sh,dispatch.py} "$d/after.sha256" "$work/tile-tools/"
bash "$work/tile-tools/run-dispatch.sh" "$src" "$prior" "$src/build/linux" \
    "$work/direct/external.o" "$work/tile-libs"
for mode in external normal restricted; do
    kind=wide
    if [[ "$mode" == restricted ]]; then kind=restricted; fi
    bash "$d/../guard.sh" "$src" "$work/tile-libs/$mode" "$work/regression-$mode" "$kind"
    bash "$d/guard.sh" "$src" "$work/tile-libs/$mode" "$work/interleave-$mode" "$kind"
done
python3 -BS "$w/relink.py" "$work/original/src/build/linux" "$prior/build/linux" \
    "$work/tile-libs" "$work/tile-servers"
~~~
