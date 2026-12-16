# Two clean builds of the Qwen3 attention change

[Output hashes](build.json) · [Build and test logs](builds.json.gz) · [Recorded driver](full.sh) · [Operator comparison](../README.md)

The regular Linux build and the restricted build started with empty CMake directories. Both used the patched [b13171 source export](../build.json), GCC 14.2.0 and the project's offline desktop builder. The builder checked instruction encodings, ran its kernel and stock tests, then printed the CPU features. The AMD EPYC 9V74 host supports AVX-512 VNNI. The restricted build disables wide and VNNI dispatch in code. This tests the fallback on the same processor.

The new binaries were compiled separately from the [operator experiment](../README.md). The server hashes differ between builds. The request comparisons use the server recorded in the operator experiment. The checks here cover compilation and native correctness.

## What ran

Three extra runs of `check-kquants` per build compared 915 worker chunks **per run**, including the unchanged 16-head layout, the new 32-head layout and three incompatible layouts. Each run checked the complete worker output against b13171. An independent probe launched another 16 processes per build, reproducing all 32 [prior transcripts](../native.json.gz) byte for byte.

| Build | Ninja steps | Default wide chunks | All switches | All switches with VNNI and AVX-512 disabled | Wide chunks in isolated probes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regular | 225 | 0 | 226 | 0 | 63 of 840 |
| Restricted | 216 | 0 | 0 | 0 | 0 of 840 |

The three switches are `LLMCPU_KV512`, `LLMCPU_KV512_PREFETCH` and `LLMCPU_KV512_LONG`. Selection counts refer to wide instructions. They do not measure latency.

## Check without models or binaries

From the repository root with Python 3.11 or newer and GNU patch, run the following.

~~~bash
d=results/desktop/kv-wide/four/rebuild
python3 -BS "$d/audit.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

The checker reconstructs the source identity, verifies the two complete build logs, checks all dispatch counts and compares the raw probe transcripts with the original experiment. The original collection also checked each executable, static library and probe against its recorded digest.

## Repeat the two builds

Use an x86-64 Linux machine with AVX-512 VNNI, the [desktop build tools](../../../../../DESKTOP.md#linux-x86-64), the pinned llama.cpp checkout and the repository history. These commands use a fresh directory and need no model. Binary hashes can depend on the compiler and build paths. The [original driver](full.sh) uses the recording machine's directories.

~~~bash
set -euo pipefail
p="$PWD/results/desktop"
w=$(mktemp -d)/independent
bash "$p/kv-wide/hint/integrated/rebuild.sh" "$w"
s=$w/src
for k in kv-wide/long avx512/windows-paired kv-wide/four; do
    gzip -dc "$p/$k/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
done
ln -s "$PWD/.deps" "$s/.deps"
ln -s "$PWD/results" "$s/results"
python3 -BS "$p/kv-wide/four/check.py" --source "$s"
for b in linux desktop-avx2; do
    mode=wide
    opts=()
    if [[ $b == desktop-avx2 ]]; then mode=restricted; opts=(--test-avx2); fi
    (cd "$s" && JOBS=1 bash scripts/build_desktop.sh --offline "${opts[@]}")
    check="$s/build/$b/bin/check-kquants"
    base=(env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0)
    flags=(LLMCPU_KV512=1 LLMCPU_KV512_LONG=1 LLMCPU_KV512_PREFETCH=1)
    "${base[@]}" "$check"
    "${base[@]}" "${flags[@]}" "$check"
    "${base[@]}" "${flags[@]}" LLMCPU_AVX512=0 LLMCPU_VNNI=0 "$check"
    bash "$p/kv-wide/four/guard.sh" "$s" "$s/build/$b" "$w/probe-$b" "$mode"
done
~~~
