# Exact shortcuts for uniform attention masks

The [b13171 tiled prompt loop](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/ops.cpp#L9337-L9429) converts each mask element to FP32, multiplies it by the slope and writes a temporary panel. Each query head repeats this operation. On long causal prompts most 64-column tiles are far enough from the diagonal for every cell to be visible or for every cell to be hidden.

## Selection and arithmetic

Use `LLMCPU_FA512=1 LLMCPU_FA512_MASK=1` with the tiled prompt build. `LLMCPU_FA512_PACK=1` independently enables key transposition. The original AVX-512, reference, stock, FP32 and shape checks still apply. A candidate tile has one shared FP16 mask for all heads and sequences, 64 columns, one through 64 valid query rows, no index table, no bias and slope exactly one.

The classifier reads two unaligned 64-byte vectors per valid row. Bitwise OR and AND reduce the rows. These integer operations leave the floating-point environment unchanged. The three outcomes use different amounts of work.

| Valid mask entries | Action |
| --- | --- |
| Every half is `0x0000` | Use the original FP32 vector addition with a constant row of 64 positive zeros. |
| Every half is `0xfc00` | Skip this tile before reading keys or values. |
| Any other pattern | Use the full original mask conversion and addition. |

The negative-infinity check requires both the OR and the AND of every pair of halves to equal `0xfc00fc00`. An OR check alone would misclassify a mixture of zeros and negative infinities. A negative zero also forces the general branch. Even adding positive zero can change a score's sign bit under the default rounding mode.

A full uniform tile avoids 4,096 scalar conversions and 16 KiB of temporary mask writes. The classifier still reads the 8 KiB input mask. The shortcut also removes the original initial 16 KiB clear once per query tile. A mixed tile writes every valid row before the addition can read it. Padding rows have no effect on the valid outputs. Mixed tiles incur a second mask read, so timing should include both short and long prompts.

With `LLMCPU_TRACE=1`, the first successful uniform classification emits `llmcpu tiled attention mask AVX-512`. An entirely hidden tile needs no matrix product. Parallel workers can start on different parts of the causal mask, so this marker can precede or follow the product marker. A process that sees only mixed tiles emits no mask marker.

## Native checks

The direct probe checks every FP16 encoding at all 64 lane positions in a row of positive zeros and a row of negative infinities. Guard pages check both ends of tiles of 1 through 64 rows with 128, 130, 258 and 8,192 byte strides. The addition comparison covers signed zeros, subnormals, nonfinite score inputs, four rounding modes and two denormal settings.

The graph controller compares inputs, all FP32 output bytes and dispatch traces between two separately linked executables. It tests visible and hidden tiles, alternating general and uniform tiles, mixed signed zeros, padded masks, disabled settings and the independent key transpose. Each invocation requires a new output directory.

From the project root set `d` to the directory containing the four test files. Set `before` to the clean parent source export, `after` to the mask variant and `work` to an existing scratch directory. Both source exports need the corresponding Linux and restricted builds.

~~~bash
set -euo pipefail
bash "$d/mask.sh" "$after" "$after/build/linux" "$work/direct"
python3 -BS "$d/guard.py" run "$after/build/linux" "$before/build/linux" "$work/wide" wide --pack
python3 -BS "$d/guard.py" run "$after/build/desktop-avx2" "$before/build/desktop-avx2" "$work/restricted" restricted --pack
python3 -BS "$d/guard.py" audit --files "$work/wide/proof.json" "$work/restricted/proof.json"
~~~

## Checked results

[Native identities](build.json) · [Graph transcripts](native.json.gz) · [Combined change](release.patch.gz) · [Previous comparison](../pack/README.md)

The regular and restricted builds both matched all 10,971,136 output values across 63 pairs of CPU graphs. Both original servers were reproduced byte for byte before the [link step](../relink.py) replaced the generated attention operator.

| Linux build | Graph pairs | Wide matrix products | Key transposes | Mask shortcuts |
| --- | ---: | ---: | ---: | ---: |
| Regular | 63 | 25 | 21 | 9 |
| Restricted | 63 | 0 | 0 | 0 |

These columns count graphs reporting first use. Each graph runs in its own process. The [standalone comparison](mask.cpp) tested 8,388,608 combinations of FP16 values, lane positions and background masks, 34,304 tiles against guard pages, and 1,064,960 FP32 additions at four rounding modes with each of two denormal settings. These are native arithmetic and dispatch checks.

## Verify or repeat

Verify the evidence from the project root with Python 3.11 or newer and GNU patch. No local model, executable or SIMD support is required.

~~~bash
d=results/desktop/avx512/prompt-attention/mask
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

To rebuild on an AVX-512 VNNI Linux machine, first follow the [clean build instructions](../../../kv-wide/four/rebuild/README.md#repeat-the-two-builds), keeping `s` set to the clean parent. The mask patch includes both matrix products and the key transpose. Apply it once to the parent.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/prompt-attention/mask"
before="$s"
work=$(mktemp -d)
after="$work/src"
mkdir "$after"
cp -a "$before"/{src,scripts,tests,examples,Makefile,README.md,DESKTOP.md,llmcpu.ps1} "$after/"
ln -s "$PWD/.deps" "$after/.deps"
variant="$d"
verify=()
if [[ ${rows:-0} == 1 ]]; then variant="$d/rows"; verify=(--rows); fi
gzip -dc "$variant/release.patch.gz" | patch -d "$after" -p1 -F0 --batch --forward -s
python3 -BS "$d/verify.py" "${verify[@]}" --source "$after"
obj=llama/ggml/src/CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o
for b in linux desktop-avx2; do
    opt=OFF
    flags=()
    if [[ $b == desktop-avx2 ]]; then opt=ON; flags=(--restricted); fi
    out="$after/build/$b"
    cmake -S "$after/src/desktop" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_TEST_AVX2_ONLY="$opt" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    ninja -C "$out" -j 1 "$obj"
    python3 -BS "$d/../relink.py" "$before/build/$b" "$out" "$work/link-$b" --pack "${flags[@]}"
done
~~~

Use the graph and direct commands in [Native checks](#native-checks) with the same `before`, `after`, `d` and `work` variables. The [row-bound variant](rows/README.md) uses the same probes.
