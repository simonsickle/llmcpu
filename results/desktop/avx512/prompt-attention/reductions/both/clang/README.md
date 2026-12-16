# Clang check of the AVX-512 maximum and softmax

[Native records](run.json.gz) · [GCC comparison](../README.md) · [Qwen3 measurements](../serve/summary.md)

Clang 20.1.2 from Zig 0.15.2 compiled the generated attention operators and both numerical probes for x86-64 GNU/Linux with GCC 14 headers. The graph driver, the other library members and the reference softmax used GCC. Each Clang graph matched the original control and the GCC candidate on input and output bytes. Both compilers selected the same operations in every test.

| Clang operator | Graph pairs | FP32 outputs per path | Graphs with wide maximum | Graphs with wide softmax | EVEX instructions in object |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular | 78 | 12,937,216 | 28 | 24 | 886 |
| Restricted | 78 | 12,937,216 | 0 | 0 | 0 |

The [maximum probe](../../max/maximum.cpp) checked 2,097,152 rows and 2,048 guarded tiles. The [softmax probe](../../softmax/probe.cpp) compared 73,499,648 FP32 values and 1,148,432 FP64 sums. Both matched b13171 and preserved floating-point status and control bits under all 16 combinations of rounding, flush-to-zero and denormals-are-zero modes.

The compiler reported a signedness warning in the existing attention selector and suggested marking an unreachable packing stub as non-returning in the restricted build. Both objects passed on the same AVX-512 VNNI host. The restricted build exercises fallback by compilation. The [timings](../serve/summary.md) used the GCC server.

## Check the records

Run from the project root with Python 3.11 or newer and GNU patch. The [verifier](verify.py) checks the complete dispatch traces, graph fingerprints, compiler output, probe receipts and library identities against the GCC evidence.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/reductions/both/clang
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Follow the [combined build](../README.md#repeat-on-linux) and keep its `old` and `candidate` paths. Install the [Clang environment](../../../clang/README.md) with the Zig 0.15.2 Python package and GCC 14 C++ headers. Use an AVX-512 VNNI processor and a fresh directory on an executable filesystem.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/reductions/both/clang
work=$(mktemp -d)
python3 -B "$d/../../../clang/clang14.py" "$candidate" "$work/objects"
bash "$d/graphs.sh" "$old" "$work/objects" "$work/graphs"
bash "$d/probes.sh" "$candidate" "$old/build/linux" "$work/direct"
~~~

The verifier's `--record` and `--compare` options use the original machine's paths. The default verification reads only this repository.
