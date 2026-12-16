# Exact reductions for 64-column attention rows

Two independent Linux AVX-512 experiments start from the [same generated operator](../windows/README.md). The [maximum](max/README.md) changes how each query finds its largest score. The [softmax](softmax/README.md) evaluates more exponentials per instruction while keeping the original eight-term groups and ordered sum. Each patch applies separately to the parent. Their tests cover numerical agreement and feature selection.

| Experiment | Linux caller | Paired graphs | Matched FP32 outputs | Graphs using the new path |
| --- | --- | ---: | ---: | ---: |
| [Maximum](max/build.json) | Regular | 66 | 11,364,352 | 25 |
| Maximum | AVX2 only | 66 | 11,364,352 | 0 |
| [Softmax](softmax/build.json) | Regular | 66 | 11,364,352 | 21 |
| Softmax | AVX2 only | 66 | 11,364,352 | 0 |

Every candidate has its own [direct numerical test](max/maximum.cpp) or [softmax comparison](softmax/probe.cpp). The graph checks include masked rows, partial tiles, stock settings and disabled flags. The ordinary build uses the wide products on 28 graphs, the key transpose on 24 and uniform masks on 12. A graph counts once per feature when the native process logs first use. The restricted build uses none of those features.

The linker replays each [clean parent](../../../kv-wide/four/rebuild/README.md) command with the original libraries and checks the executable byte for byte. It replaces only the generated CPU operator object for the candidate. Both the input bytes and the entire FP32 output must match between the original and modified graph executables. Each trajectory also matches the [row-bound experiment](../mask/rows/README.md). The stored records include command lines, link inputs, output hashes and original test transcripts.

## Check the records offline

Run from the project root with Python 3.11 or later and GNU patch. The [verifier](verify.py) reconstructs the selected source delta, checks the build and direct test records and replays each graph audit. No local weights, compiler or AVX-512 hardware are needed.

```bash
set -euo pipefail
p=results/desktop/avx512/prompt-attention/reductions
(cd "$p" && sha256sum -c SHA256SUMS)
for name in max softmax; do
    python3 -BS "$p/verify.py" "$name"
    (cd "$p/$name" && sha256sum -c SHA256SUMS)
done
```

The [recorder](record.py) uses the original machine's private files. It verifies every physical link input, the control executable, both graph binaries, the direct checks, the entire source export and the archived results. Its `--compare` mode repeats that comparison without writing files.

## Run an experiment

Use Linux x86-64 with AVX-512 VNNI, GCC, Ninja and the pinned llama.cpp source. Follow the [source preparation commands](../windows/README.md#build-and-run-on-linux) through the `verify.py --source` step. Keep `old` set to the clean parent export with both complete builds. Keep `s` set to the unmodified Windows-compatible source export. These Linux tests require no Windows toolchain.

Set `name=max` or `name=softmax` in a shell at the repository root. Each invocation requires a new directory on an executable filesystem.

```bash
set -euo pipefail
p="$PWD/results/desktop/avx512/prompt-attention/reductions"
d="$p/$name"
work=$(mktemp -d)
candidate="$work/src"
mkdir "$candidate"
cp -a "$s"/{src,scripts,tests,examples,Makefile,README.md,DESKTOP.md,llmcpu.ps1} "$candidate/"
ln -s "$PWD/.deps" "$candidate/.deps"
gzip -dc "$d/release.patch.gz" | patch -d "$candidate" -p1 -F0 --batch --forward -s
python3 -BS "$p/verify.py" "$name" --source "$candidate"
obj=llama/ggml/src/CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o
for build in linux desktop-avx2; do
    flag=OFF
    opts=(--pack)
    if [[ "$build" == desktop-avx2 ]]; then
        flag=ON
        opts+=(--restricted)
    fi
    out="$candidate/build/$build"
    cmake -S "$candidate/src/desktop" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_TEST_AVX2_ONLY="$flag" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    ninja -C "$out" -j1 "$obj"
    python3 -BS "$p/../relink.py" "$old/build/$build" "$out" "$work/link-$build" "${opts[@]}"
done
probe=maximum
if [[ "$name" == softmax ]]; then probe=softmax; fi
bash "$d/$probe.sh" "$candidate" "$old/build/linux" "$work/direct"
python3 -BS "$d/graph.py" run "$candidate/build/linux" "$old/build/linux" "$work/wide" wide --pack
python3 -BS "$d/graph.py" run "$candidate/build/desktop-avx2" "$old/build/desktop-avx2" "$work/restricted" restricted --pack
python3 -BS "$d/graph.py" audit --files "$work/wide/proof.json" "$work/restricted/proof.json"
```
