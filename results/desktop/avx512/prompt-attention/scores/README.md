# Scaling AVX-512 attention scores in registers

[Source change](release.patch.gz) · [Build and tests](build.json) · [Native records](native.json.gz) · [Server link](../variants/score107.json)

Can the attention kernel scale the score matrix before storing it? On fully visible tiles, every mask element is positive zero. The [Linux candidate](fa512_scores.inc) starts the 128-term dot products from positive zero, then multiplies by the scale and adds the zero mask in registers. The multiplication and addition still round separately. Adding zero matters when a negative result rounds to negative zero. The subsequent product that combines the values keeps its original accumulator.

The candidate requires `LLMCPU_FA512=1`, `LLMCPU_FA512_MASK=1` and `LLMCPU_FA512_SCORES=1`. Hidden and mixed tiles retain the existing paths. The kernel declines when floating-point exceptions are unmasked. If a candidate score is nonfinite, the kernel restores the original floating-point state and the caller reruns the original product, scale and mask operations. This preserves the original handling of NaN payloads.

## What matched

The [direct probe](probe.cpp) checks the output bytes and MXCSR after every tile. With GCC 14.2 and again with Clang 20.1.2, all 4,096 guarded tiles matched the reference, covering 8,519,680 FP32 scores per compiler. Cases include 1 to 64 rows, 16 pointer offsets, all four rounding modes and every combination of flush-to-zero and denormals-are-zero. Guard pages and output sentinels check boundaries. The probe also verifies six unmasked exception settings.

The [graph test](graph.py) compares each pair's complete input and output bytes and checks the recorded digests against the [earlier maximum and softmax experiment](../reductions/both/README.md). Three additional cases test the unset, `0` and `01` switch values. The regular CPU library in this test also supplied the [experimental server](../variants/score107.json).

| Linux operator | Graph pairs | FP32 outputs per path | Graphs using fused scores | EVEX instructions in object |
| --- | ---: | ---: | ---: | ---: |
| Regular | 81 | 13,330,432 | 21 | 1,203 |
| Restricted | 81 | 13,330,432 | 0 | 0 |

These checks establish numerical agreement and dispatch on the tested inputs. Inference speed requires separate measurements.

## Verify offline

Run from the repository root with Python 3.11 or newer and GNU patch. The [verifier](verify.py) reconstructs the three files from the [generated patch](candidate.patch.gz) and the [staged patch](release.patch.gz). It checks both compiler transcripts, graph pairs, dispatch traces and the operator identity in the link record. No GGUF or AVX-512 hardware is required. Add `--history` with the project's SHA-256 Git history to check the preimages against [the original revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113). The [recorder](record.py) uses files on the original machine.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/scores
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Use a Linux AVX-512 VNNI host with the pinned b13171 checkout, CMake, Ninja, GCC 14 and the [Clang environment](../clang/README.md). Prepare the two clean control builds as in the [earlier tests](../reductions/README.md#run-an-experiment), keeping their source path in `old`. The graph audit requires those exact control library hashes. A different build path or toolchain can change them. Run from this repository with a fresh executable scratch directory.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/prompt-attention/scores"
work=$(mktemp -d)
s="$work/src"
mkdir "$s"
git archive 546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113 \
    src scripts tests examples Makefile DESKTOP.md README.md llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps" "$s/.deps"
python3 -BS "$d/patch.py" "$s" "$work/trial.patch"
gzip -dc "$d/candidate.patch.gz" | cmp - "$work/trial.patch"
patch -d "$s" -p1 -F0 --batch --forward -s <"$work/trial.patch"
python3 -BS "$d/verify.py" --source "$s"
for tool in gcc clang; do
    bash "$d/probe.sh" "$s" "$old/build/linux" "$work/probe-$tool" "$tool"
done
cmp "$work"/probe-{gcc,clang}/run.log

lib=llama/ggml/src
obj="$lib/CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o"
for b in linux desktop-avx2; do
    flag=OFF
    mode=wide
    if [[ "$b" == desktop-avx2 ]]; then flag=ON; mode=restricted; fi
    out="$s/build/$b"
    ref="$old/build/$b"
    cmake -S "$s/src/desktop" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_TEST_AVX2_ONLY="$flag" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    ninja -C "$out" -j1 "$obj"
    cp -p "$ref/$lib"/libggml{,-base,-cpu}.a "$out/$lib/"
    ar rs "$out/$lib/libggml-cpu.a" "$out/$obj"
    ar p "$out/$lib/libggml-cpu.a" desktop-ops.cpp.o | cmp - "$out/$obj"
    python3 -BS "$d/graph.py" run "$out" "$ref" "$work/$mode" "$mode" --pack
done
python3 -BS "$d/graph.py" audit --files "$work/wide/proof.json" "$work/restricted/proof.json"
~~~
