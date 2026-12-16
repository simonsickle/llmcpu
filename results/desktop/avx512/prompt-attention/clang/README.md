# AVX-512 prompt attention with a second compiler

[Operator source](../release.patch.gz) · [Build output and graph logs](run.json.gz) · [Original GCC comparisons](../README.md)

Zig 0.15.2's Clang 20.1.2 compiled the two CMake-generated Linux attention translation units for x86-64 GNU/Linux using the host's GCC 14 C++ headers. The remaining static library members and the graph driver used GCC 14.2.0. Only the attention object changed between the two candidate graph builds.

Each configuration matched the [clean control](../../../kv-wide/four/rebuild/README.md) and the corresponding GCC candidate on all physical input and FP32 output bytes. The Clang compiler emitted 644 EVEX instructions across the regular translation unit and zero across the restricted unit. Static counts describe the compiled file.

| Operator | Graph pairs | FP32 outputs per path | Wide product selections |
| --- | ---: | ---: | ---: |
| Clang, regular | 36 | 5,658,624 | 8 |
| Clang, restricted | 36 | 5,658,624 | 0 |

The checks cover CPU graphs on one AVX-512 VNNI host. All [model timings](../serve/summary.md) used the GCC executable. Check the stored evidence offline from the project root with Python 3.11 or newer.

~~~bash
d=results/desktop/avx512/prompt-attention/clang
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

To repeat this Linux test, follow the [products-only build](../README.md#repeat-on-an-avx-512-vnni-linux-cpu) using the GCC 14 headers and install the matching Zig Python package in the build environment. Keep `s` and `new` set to the parent and candidate source directories. The operator compile commands come from the candidate's two CMake build directories.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/clang
work=$(mktemp -d)
python3 -B "$d/clang14.py" "$new" "$work/objects"
bash "$d/clang-check.sh" "$s" "$work/objects" "$work/graphs"
~~~
