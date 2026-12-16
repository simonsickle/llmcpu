# Windows x64 checks on two Linux attention builds

The [combined build](../../kv-wide/hint/integrated/README.md) and [extended-context build](../../kv-wide/long/README.md) passed the same Linux Win64 calling convention test. The test compiles the Windows assembly paths as ELF, links them to the matching native kernel suite and checks preserved registers and stack alignment. It detected the intentional XMM6 overwrite in each build.

| Dispatch | [Combined](release90-abi.log.gz) | [Extended](long91-abi.log.gz) |
| --- | ---: | ---: |
| Default | 271 / 477 | 271 / 477 |
| 256-bit | 198 / 477 | 198 / 477 |
| AVX2 | 88 / 477 | 88 / 477 |
| Stock | 21 / 477 | 21 / 477 |

Counts are distinct assembly wrappers entered in that run. The sets overlap. The attention opt-ins stayed off in these ABI runs. The [combined](release90.sha256) and [extended](long91.sha256) hashes link each check to its Linux executable and static libraries.

In a separate [cross-compilation](../prefetch/windows.py), Zig 0.15.2 and Clang 20.1.2 compiled two Windows GNU x64 objects for each dispatch setting in each source tree. Both [combined](release90-coff.log) and [extended](long91-coff.log) operators had four AVX-512 attention loops. Only the two prefetch variants had T0 hints, four in each. Neither restricted object had a paired AVX-512 loop. The compiler banner reports the host. The driver passes `-target x86_64-windows-gnu` and checks the target object format.

These are Linux execution and Windows code generation checks. They do not test the Windows loader, MSVC integration, SEH or Windows inference speed. In these source revisions the MSVC C++ build still uses the fallback for this particular attention helper.

## Verify

From the repository root with Python 3.11 or newer, run the following commands.

~~~sh
d=results/desktop/avx512/attention-builds
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/check.py"
~~~

## Reproduce

Use Linux x86-64 with AVX-512 VNNI, the [desktop prerequisites](../../../../DESKTOP.md#linux-x86-64), GNU patch, binutils and the [Zig environment](../prefetch/README.md#repeat-on-linux). A complete SHA-256 checkout is needed to reconstruct the source. These checks require no model.

~~~bash
set -euo pipefail
work=$(mktemp -d)
root="$PWD"
for name in release90 long91
do
    bash results/desktop/kv-wide/hint/integrated/rebuild.sh "$work/$name"
    src="$work/$name/src"
    build="$work/$name/build"
    if [[ $name == long91 ]]; then
        gzip -dc results/desktop/kv-wide/long/release.patch.gz | patch -d "$src" -p1 -F0 --batch --forward -s
        python3 -BS results/desktop/kv-wide/long/archive.py --source "$src"
    fi
    cmake -S "$src/src/desktop" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA="$root/.deps/llama.cpp" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    CMAKE_BUILD_PARALLEL_LEVEL=1 python3 -BS "$src/scripts/check_win64_abi.py" --build-dir "$build"
    python3 -B results/desktop/avx512/prefetch/windows.py --repo "$src" --stage "$src" --build "$build"
done
~~~

Toolchains and paths can change binary digests and register allocation. Check the reported coverage and disassembly on the new machine.
