# Pairing four queries per KV head through 8,192 positions

[Measurements](summary.md) · [Statistics and original digests](captures.json) · [Build receipt](build.json) · [Source change](release.patch.gz)

This experiment combines the [Qwen3 4B four-query layout](../README.md) with the [long-context comparison on Qwen3 0.6B](../../long/serve/README.md). For each of eight key/value heads, two consecutive pairs of queries can share key and value conversions. The extension keeps the established dot products and accumulation order.

Both settings use the same Linux executable, original mapped [Qwen3 4B Instruct 2507 Q4_K_M weights](../../../avx512/q4-decode/four/README.md), one slot and three workers on logical CPUs 0, 2 and 4. Both request paired AVX-512 attention and prefetch. The ordinary setting A stops pairing above 4,096 keys. Setting B adds `LLMCPU_KV512_LONG=1`. It permits pairing for a single query position when the cache length, including padding, is at most 8,192 and the mask exposes keys at positions 2,049 and 4,097. Padding alone cannot enable the extension.

The [native tests](native.py) compare the workers' partial sums and exercise visibility, shape and dispatch boundaries. The [native transcript](native.log) records the controls. Eight complete attention graphs compare 4,096 FP32 values each under six settings, including a restricted AVX2 build of the attention unit. The [build check](build.py) binds the generated attention unit, compiled object, header dependencies, release settings and server to the measured change. Testing the Microsoft x64 calling convention on Linux does not measure Windows performance.

## What is timed

The [driver](four.py) constructs fixed token sequences from the [published directory input](../../../batching/prefix-blocks/dense/long/README.md). Their shared prefixes are chosen to reach the boundary and make the cache work reproducible. Both settings request AVX-512 prompt attention, key packing and the mask shortcut. Each has its own running server and only one request runs at a time. The initial requests per setting are as follows.

| Setup request | Prompt tokens | Cached tokens | Tokens evaluated |
| --- | ---: | ---: | ---: |
| Cross the boundary | 4,095 | 0 | 4,095 |
| Extend | 4,097 | 3,840 | 257 |
| Warm replay | 4,097 | 4,096 | 1 |
| Extend again | 7,169 | 4,096 | 3,073 |
| Warm replay | 7,169 | 7,168 | 1 |

Each request returns 17 greedy token IDs with natural stops disabled. The full score check compares both settings at all 85 output positions. Every position contributes 151,936 FP32 values. The check also requires matching delivered IDs, answer bytes and cache work. It checks the first use of pairing before crossing 4,096 and the extended kernel on the other side. The raw questions and fixed-length outputs serve as a performance workload. No answer quality is inferred from this comparison.

The timing run requires the score check from the same deployment. It omits score and delivered-ID tracing. Immediately after the warm replay at each length, the driver alternates requests between the two servers in eight matched pairs in AB, BA, BA, AB, BA, AB, AB, BA order. Each timed request evaluates one prompt token. The primary interval between the first and last tokens covers 16 generation steps. The other clocks cover the first token, the full HTTP request and server-reported decode time. Server launch and processing the long initial prompts are outside those intervals.

The first diagnostic run stopped when the execution session ended after seven of ten responses. It produced no complete report. We checked the executable and source hashes and repeated all ten responses from a fresh start. The archive uses the complete run only.

## Check the archive offline

Use Python 3.11 or later from the repository root. Keep the earlier reference archives in place. The [collector](collect.py) uses the [shared archive writer](../../../batching/prefix-blocks/dense/partial/collect.py), rechecks the emitted console transcripts, verifies the prompt work and reconstructs ratios and wins from original clocks. Add `--complete` to require the timing run too. In the original Git history, add `--history` to check the 357 [parent files](parent.sha256) at the [measured revision](base.txt) and verify that the [patch generator](patch.py) and recorded patch yield identical [changed files](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/quad/long
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_four.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Reproduce the comparison

Start with the [Linux build prerequisites](../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp`, the original `qwen3-4b` GGUF under `models` and an idle x86-64 host supporting AVX-512 VNNI on logical CPUs 0, 2 and 4. Keep enough memory available for two servers. Build in a new directory. The executable digest may depend on the compiler and build path, so generate a fresh launch manifest and keep it with the new measurements.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/quad/long"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{before,after,parent,source}.sha256 "$w/"
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
python3 -BS "$d/build.py" --files "$w" --source "$s" >"$w/build.json"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
for action in prepare preflight; do
    python3 -BS "$d/four.py" "$action" --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
done
for phase in check time; do
    run="$w/long158-$phase"
    extra=()
    if [[ $phase == time ]]; then extra=(--proof "$w/long158-check.json"); fi
    taskset -c 0,2,4 python3 -BuS "$d/four.py" "$phase" --source "$s" --pins "$w/launch.sha256" \
        --out "$run.json" "${extra[@]}" >"$run.log" 2>&1
    python3 -BS "$d/four.py" audit --pins "$w/launch.sha256" --out "$run.json" "${extra[@]}" | cmp - "$run.log"
done
~~~
