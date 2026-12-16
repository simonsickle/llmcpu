# Allocating KV pages when the model needs them

[Measurements](summary.md) · [Build receipt](build.json) · [Launch manifest](launch.sha256) · [Statistics](captures.json) · [Source change](release.patch.gz)

A short answer can use just a few dozen positions in a large key/value cache. In the [short-question comparison](../../avx512/prompt-attention/automatic/short/README.md), server loading accounted for much of the time before the first answer byte. This trial asks how much of that wait and resident memory we can save by changing how the CPU cache gets its initial zeros.

## What changes

Both settings use the same Linux server and Qwen3 0.6B Q8_0 model with three workers and `--tuned-ops`. A sets `LLMCPU_KV_PAGES=0` and allocates the cache in the usual way. B sets `LLMCPU_KV_PAGES=1` and gives each eligible allocation its own private anonymous mapping. On Linux, a successful `madvise(MADV_DONTNEED)` on this mapping discards its backing pages and makes subsequent reads return zero until the model writes new values. Padding must read back as zero too. Nonzero fills and failed discards write the entire buffer explicitly. If mapping fails, the allocator can fall back to the usual CPU allocation.

The [patch](patch.py) changes a private copy of the pinned memory source on Linux x86-64 CPU-only builds. Only real KV cache allocations of at least 16 MiB using the standard CPU buffer type are eligible. The borrowed GGUF mapping, scratch space and other buffer types keep their original allocation and release rules. The setting leaves the cache shape, arithmetic, worker count and context limits intact.

The virtual size still grows with the context. Each token has 28 layers, eight KV heads, 128 components per head, K and V, and two bytes per component. The cache reserves 448 MiB at 4,096 positions and 896 MiB at 8,192. The model can fault pages into memory later while processing the prompt or generating tokens. Plan for the full cache when a request might use it all.

## What the checks measure

The [native test](pages.cpp) links the server build’s static libraries. Its [16 checks](native.log) cover settings, ownership, the 16 MiB threshold, a partial last page, zero and nonzero resets, a sparse allocation above 4 GiB and fallback when allocation or clearing fails. The [build check](build.py) compares the generated source with the pinned allocator, requires the compiled object to depend on the new header and checks the linked server for the page controls.

The [launcher driver](pages.py) reuses the [three-worker chat diagnostics](../../avx512/prompt-attention/automatic/README.md). The short question asks for the capital of France. The article asks how three cache policies divide work, then the conversation asks which policy assigns all misses to host computation. A separate one-shot article run provides the longer timed case. Each diagnostic compares A and B with the corresponding earlier CPU reference, including the short answer at the larger context. It checks work counts, stop reason, decoded text, every delivered token ID and every full vocabulary vector by digest. Each output position includes 151,936 FP32 scores. There is no numerical tolerance. Matching this model’s response does not establish factual accuracy.

The first check uses AVX-512 VNNI. The second restricts the same executable to the AVX2 fallback after selecting the same operators. Each check requires the expected CPU dispatch and cache work. B must report the expected mapping size and successful page discards. After each answer the diagnostic reads Linux `VmHWM` from the server’s `/proc` status. The report gives the largest sampled resident high-water mark for that server, including weights and other memory, in MiB. One sample per arm and case cannot establish a typical peak across machines.

Timings require both checks. Each command launches a fresh Python interpreter and server, with no score tracing or memory sampling. The GGUF is read to check its hash before each set of launches, so its pages can already be cached. Trials use logical CPUs 0, 2 and 4 on Linux. The run has 12 pairs per short context and four pairs for the article. The order AB, BA, BA, AB repeats. The first four rounds include all three prompts. The remaining rounds use both short contexts. The order of prompts reverses on alternate rounds.

The first-byte and exit clocks include startup. Exit also includes shutdown. Loading is the launcher’s own interval through readiness, rounded to 10 ms. CPU time and minor faults come from differences in Linux `getrusage(RUSAGE_CHILDREN)` across each fresh command, including the server. CPU time sums user and kernel time over threads. Minor faults can arise in other parts of the process too.

## Check the archive offline

Use Linux and Python 3.11 or later from the repository root. The [collector](collect.py) uses the [shared archive writer](../../batching/prefix-blocks/dense/partial/collect.py). It replays the original logs, recounts vocabulary rows and KV resets, and rebuilds the paired statistics from the launch records. Add `--complete` to require both score checks and the timing run. With the original Git history available, `--history` verifies all 357 [parent files](parent.sha256) at the [measured revision](base.txt) and checks that the recorded patch and regenerated patch reproduce the same [changes](after.sha256).

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/pages
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_pages.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on a Linux CPU

Use the [desktop prerequisites](../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp` and the bundled `qwen3-0.6b` download under `models`. The native checks require GNU-style linker wrapping, an executable temporary directory and enough address space for the sparse test. Use an otherwise idle Linux x86-64 host supporting AVX-512 VNNI and the logical CPUs above. Keep the earlier measurements in the repository. Build in a fresh directory and generate a new launch manifest because the server hash can vary with the toolchain and build path.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/pages"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps" "$s/models"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models/qwen3-0.6b" "$s/models/qwen3-0.6b"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{before,after,parent,source}.sha256 "$w/"
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
python3 -BS "$d/build.py" --files "$w" --source "$s" >"$w/build.json"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
for action in prepare preflight; do
    python3 -BS "$d/pages.py" "$action" --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
done
cmd=(taskset -c 0,2,4 python3 -BuS "$d/pages.py")
args=(--pins "$w/launch.sha256" --source "$s")
f="$w/pages167"
"${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
"${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
"${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
for phase in check avx2 time; do
    deps=()
    if [[ $phase == time ]]; then deps=("${refs[@]}"); fi
    python3 -BS "$d/pages.py" audit --pins "$w/launch.sha256" --out "$f-$phase.json" \
        "${deps[@]}" | cmp - "$f-$phase.log"
done
~~~
