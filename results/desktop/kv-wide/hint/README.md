# Bounded prefetch in paired AVX-512 attention

[Build manifest](build.json) · [Staged change](release.patch.gz) · [Native records](receipts.json.gz) · [Four-arm model experiment](../look-live/README.md)

The Linux build keeps the [one-to-four-worker guard](../spread/README.md) and adds the prefetch-only choice from the model experiment. For a fresh native server process, set both `LLMCPU_KV512=1` and `LLMCPU_KV512_PREFETCH=1`. Keep `LLMCPU_GROUPED_KV` unset. Each switch requires exactly `1`. Using the first switch alone retains the original paired calculation.

Hints require the usual AVX-512 eligibility and separate 2,048-byte key and value position strides. If either stride differs, the existing paired helper stays available. The loop splits around masked cells and looks eight positions ahead within its current run of at most 48 rows. Each T0 hint addresses an offset inside the 256-byte head slice. The score reduction, softmax, value arithmetic, worker split and final reducer retain their previous order.

## Native results

The [recorded build](source.json.gz) used GCC 14.2 and llama.cpp b13171 on Linux x86-64. All four runs of `check-kquants` matched the upstream worker partials byte for byte, including untouched output guards. The additional fixture covers runs of lengths 1 through 48, NaNs in masked storage, finite mask offsets, signed zero and independently padded K and V strides. The restricted run disabled VNNI and AVX-512 at runtime in the same executable.

| Settings | AVX-512 chunks in the original fixture | AVX-512 chunks in each of four extra layouts |
| --- | ---: | ---: |
| Neither switch | 0 / 180 | 0 / 15 |
| Paired only | 50 / 180 | 10 / 15 |
| Paired and prefetch | 50 / 180 | 10 / 15 |
| Both with restricted dispatch | 0 / 180 | 0 / 15 |

The [linked guard](guard.sh) ran 18 fresh processes and checked another 945 worker chunks. The positive selector emitted both `llmcpu paired KV AVX-512` and `llmcpu paired KV prefetch AVX-512` once. Each stride mismatch emitted only the original paired marker. Malformed or disabled switches never emitted the prefetch marker. The disassembly shows four T0 instructions at byte offsets 0, 64, 128 and 192 in each hinted function and zero in both corresponding controls.

These results establish native correctness and dispatch. The [earlier model timings](../look-live/summary.md) used a common function table. This build selects specialized loops. Any HTTP study under `serve/` has its own checksum inventory.

## Verify without a model

From this directory in the repository, run with Python 3.11 or newer.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS archive.py
python3 -BS test_archive.py
~~~

The verifier replays the [launcher changes](../../batching/rebuild83/README.md), the worker guard and the two authored prefetch patches. It compares the resulting files with all three staged diffs. The archived Git directory entries reconstruct the launcher, worker and final SHA-256 trees without a Git checkout. Collection checked all 343 exported build files. [Four changed files](after.sha256) and [23 server inputs](sources.sha256) have separate raw SHA-256 ledgers.

Use `archive.py --extract NEW_DIRECTORY` to recover the build scripts, staged patches, compiler and suite logs, per-process traces and disassembly. The scripts document the original incremental build and scratch paths. The following commands build fresh outputs from the repository root using the [desktop prerequisites](../../../../DESKTOP.md), a complete SHA-256 history, an AVX-512 VNNI host and the local b13171 dependency.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/hint"
work=$(mktemp -d)
src="$work/source"
build="$work/build"
mkdir "$src"
python3 -BS "$d/archive.py" --extract "$work/records"
git archive 7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd | tar -x -C "$src"
(cd "$src" && git apply "$work/records/base-to-hinted.patch")
python3 -BS "$d/archive.py" --source "$src"
cmake -S "$src/src/desktop" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA="$PWD/.deps/llama.cpp" -DLLMCPU_TEST_AVX2_ONLY=OFF
cmake --build "$build" --target llama-server check-kquants --parallel 1
run_suite() {
    env -i PATH="$PATH" TMPDIR=/dev/shm LLMCPU_STOCK=0 "$@" "$build/bin/check-kquants"
}
run_suite LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1
run_suite
run_suite LLMCPU_KV512=1
run_suite LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1 LLMCPU_VNNI=0 LLMCPU_AVX512=0
bash "$d/guard.sh" "$src" "$build" "$work/guard" wide
~~~

The four suites above use the same normal binary. The last suite disables AVX-512 and VNNI at runtime. The guard's separate `restricted` argument requires a build that also omits the wide attention loops at compile time. The historical CMake file in this snapshot did not propagate that test flag to the generated attention source. The [build correction](../../avx512/fallback/restricted/README.md) covers this case. A fresh link can produce different binary digests. The manifest identifies the original executables and static libraries.

The [server comparison](serve/README.md) and [combined launcher build](integrated/README.md) have separate checksum inventories. Each can be verified from its own directory using the linked instructions.
