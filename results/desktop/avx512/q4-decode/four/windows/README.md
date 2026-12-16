# Windows calling convention for the Q4_K decoder

[Linux measurements](../summary.md) · [Adapter results](report.json) · [Windows object inspection](coff.log) · [Checker](confirm.py)

The four-row assembly entry takes six scalar arguments. This test calls the Windows version from Linux using the [existing adapters](../../../../../../scripts/check_win64_abi.py). They pass the last two arguments on the stack and check the preserved registers. The negative control deliberately corrupted XMM6 and the checker detected it.

The targeted Q4_K test matched the reference with the option off, with it on and with AVX2 forced. Enabling the switch raised the number of distinct Windows entry points reached from 24 to 25. Only that run reported the new kernel. The AVX2 control reached eight entries and reported no AVX-512 or VNNI kernels. The [Linux harness](../check.cpp) separately checks exact assembly call counts and protected memory boundaries.

A separate cross-assembly check produced an x64 COFF object with the new symbol and both unwind sections. The register tests used ELF objects with the Windows instruction path. These checks cover calling conventions, arithmetic and object creation. Native Windows loading, exception handling and timing remain untested.

## Repeat

Use the ordinary Linux build from the [four-row study](../README.md#run-a-new-comparison) with its static libraries and `check-kquants` target. Set `s` to that source tree. Each build contains a specific set of adapter symbols. The exact coverage counts below apply to the original source and host. The optional `--pins ../launch.sha256` checks the original input files and server when they are still available.

~~~bash
set -euo pipefail
python3 -BS confirm.py --source "$s" > replay.json
cmp report.json replay.json
w=$(mktemp -d)
zig cc -target x86_64-windows-msvc -c "$s/src/desktop/kquants_vl.S" -o "$w/kquants_vl.obj"
objdump -f -h "$w/kquants_vl.obj"
nm "$w/kquants_vl.obj" | grep ' T llmcpu_q4raw4_512$'
sha256sum -c SHA256SUMS
~~~

The object hash identifies this build. Paths, debugging information and compilation timestamps can change it.
