# Combining the AVX-512 maximum and softmax

[Source change](release.patch.gz) · [Build identities](build.json) · [Original records](native.json.gz) · [Graph comparison](graph.py)

The two reductions run consecutively in one Linux attention operator. The [maximum](../max/README.md) can use integer comparisons when every score in a row is normal or infinite. The [softmax](../softmax/README.md) uses the original AVX2 grouping of sums and can process a row when all differences from the running maximum are finite and have magnitude at most 86. The two decisions are independent. A row with a masked score of negative infinity can use the wider maximum and the original softmax.

Both operations require the [tiled prompt path](../../README.md) and its CPU and shape checks. Set `LLMCPU_FA512=1` and request either or both of `LLMCPU_FA512_MAX=1` and `LLMCPU_FA512_SOFTMAX=1` in the experimental build. The restricted and Windows external operators retain their original reductions.

## Coverage

Each comparison checks the exact input and output bytes of a CPU graph. The first 63 pairs use both switches. Together with the visible-mask case in that set, 15 further pairs exercise every combination of unset, `0`, `01` and `1` for each switch. Only `1` requests an operation. Each candidate output also matches the two separately archived studies.

| Linux operator | Graph pairs | FP32 values | Products | Key transposes | Uniform masks | Maxima | Softmax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Regular | 78 | 12,937,216 | 40 | 36 | 24 | 28 | 24 |
| Restricted | 78 | 12,937,216 | 0 | 0 | 0 | 0 | 0 |

Feature counts give the number of graphs with each first-use marker. Both original arithmetic probes also ran against the combined source. The [maximum probe](../max/maximum.cpp) checks 2,097,152 input rows and 2,048 guarded tiles. The [softmax probe](../softmax/probe.cpp) compares 73,499,648 FP32 outputs and 1,148,432 FP64 sums. Both check floating-point status and control bits under four rounding modes and four denormal configurations. These measurements cover correctness and dispatch.

## Verify offline

From the project root, run the [verifier](verify.py) with Python 3.11 or later and GNU patch. It applies the two independently archived changes in order, compares them to the combined change, checks both server links, verifies the probe receipts and replays all graph checks. This uses no models or native executables.

```bash
set -euo pipefail
p=results/desktop/avx512/prompt-attention/reductions/both
python3 -BS "$p/verify.py"
(cd "$p" && sha256sum -c SHA256SUMS)
```

The [recorder](record.py) is specific to the original Linux machine. Its `--compare` option repeats the checks on the physical source, link inputs, original and candidate executables and graph files without modifying the archive.

## Repeat on Linux

Start with the [source and toolchain prerequisites](../README.md#run-an-experiment) of the independent experiments. Use their `$s` source export and `$old` control builds. Keep those files intact and use a fresh work directory on an executable filesystem.

The maximum change touches lines of context in the standalone softmax patch. The [second patch](continuation.patch.gz) uses shorter context. The verifier applies it to the original files first and checks that the results are identical to the standalone softmax files. Then it applies both changes in sequence and compares the results with the joint build.

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/reductions/both"
work=$(mktemp -d)
candidate="$work/src"
mkdir "$candidate"
cp -a "$s"/{src,scripts,tests,examples,Makefile,README.md,DESKTOP.md,llmcpu.ps1} "$candidate/"
ln -s "$PWD/.deps" "$candidate/.deps"
for delta in "$p/../max/release.patch.gz" "$p/continuation.patch.gz"; do
    gzip -dc "$delta" |
        patch -d "$candidate" -p1 -F0 --batch --forward --no-backup-if-mismatch -s
done
python3 -BS "$p/verify.py" --source "$candidate"
obj=llama/ggml/src/CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o
for build in linux desktop-avx2; do
    flag=OFF
    opts=(--pack)
    if [[ "$build" == desktop-avx2 ]]; then flag=ON; opts+=(--restricted); fi
    out="$candidate/build/$build"
    cmake -S "$candidate/src/desktop" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_TEST_AVX2_ONLY="$flag" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    ninja -C "$out" -j1 "$obj"
    python3 -BS "$p/../../relink.py" "$old/build/$build" "$out" "$work/link-$build" "${opts[@]}"
done
bash "$p/../max/maximum.sh" "$candidate" "$old/build/linux" "$work/probe-max"
bash "$p/../softmax/softmax.sh" "$candidate" "$old/build/linux" "$work/probe-softmax"
python3 -BS "$p/graph.py" run "$candidate/build/linux" "$old/build/linux" "$work/wide" wide --pack
python3 -BS "$p/graph.py" run "$candidate/build/desktop-avx2" "$old/build/desktop-avx2" "$work/restricted" restricted --pack
python3 -BS "$p/graph.py" audit --files "$work/wide/proof.json" "$work/restricted/proof.json"
```
