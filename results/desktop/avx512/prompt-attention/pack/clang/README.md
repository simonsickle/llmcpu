# Clang check of the key transpose

[Native graphs and compiler output](run.json.gz) · [GCC control](../README.md) · [Product comparison](../../clang/README.md)

Zig 0.15.2 supplied Clang 20.1.2, with the system's GCC 14 C++ headers. Only the translation unit containing CPU attention changed in each Linux library. The Clang object matched the [original b13171 build](../../../../kv-wide/four/rebuild/README.md) and the GCC candidate byte for byte across 40 graph pairs per build, including all 6,182,912 FP32 output elements.

| Clang object | EVEX instructions | Graphs using wide products | Graphs using key packing |
| --- | ---: | ---: | ---: |
| Regular | 740 | 11 | 8 |
| Restricted | 0 | 0 | 0 |

The compiler reported a signedness warning in the existing attention selector. It also suggested a `noreturn` attribute on the restricted build's unreachable packing stub. The regular and restricted versions both compiled and passed. The model timings used the GCC build.

Run the offline check from the repository root.

~~~bash
d=results/desktop/avx512/prompt-attention/pack/clang
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

To repeat the build, start with the [key transpose variant](../README.md) on Linux. Use GCC 14 and the Clang environment described in the [previous comparison](../../clang/README.md). Keep `s` and `new` as the parent and candidate source paths respectively.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/pack/clang
work=$(mktemp -d)
python3 -B "$d/../../clang/clang14.py" "$new" "$work/objects"
bash "$d/clangpack.sh" "$s" "$work/objects" "$work/graphs"
~~~
