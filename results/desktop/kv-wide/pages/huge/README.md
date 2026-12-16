# Transparent huge pages for a long Qwen3 0.6B conversation

[Results](summary.md) · [Statistics and capture digests](captures.json) · [Build](build.json) · [Change under test](release.patch.gz)

A larger page lets a single cached address translation cover more of the key/value cache. That can save page-table lookups as the CPU repeatedly reads a long prompt. Large pages can also allocate extra memory and make the first writes more expensive. This Linux experiment uses the [demand-zero KV allocator](../README.md) and [paired AVX-512 attention](../../long/serve/README.md) on a mapped Q8_0 model with a single 8,192-position slot.

Both settings use `LLMCPU_KV_PAGES=1`. A leaves the page-size decision to Linux. B adds `LLMCPU_KV_HUGE=1`. The [patch generator](patch.py) adds code that requests `MADV_HUGEPAGE` on the private KV mapping before its first write. The kernel may reject the hint or accept it without backing the region with huge pages. The code keeps the original mapping in either case. It leaves model weights and system policy alone.

The [native tests](native.py) exercise accepted and rejected hints, the real Linux call, invalid settings, ordinary allocations, failed mappings, tail pages and a sparse allocation over 4 GiB. The [transcript](native.log) counts mapping, hint, clear and release operations. The [build verifier](build.py) checks the generated source, header dependencies, compiled memory object and server using the [earlier verifier](../build.py) with an extra binary marker for the new option.

## What counts as a comparison

The [driver](huge.py) uses three workers on logical CPUs 0, 2 and 4. It runs one server per setting, with one request active at a time. The driver reads each Linux server’s `/proc/PID/smaps` once when ready and after the first request at each new prompt length. The snapshots report the size of the private anonymous mapping, its resident pages, its `AnonHugePages`, the `hg` flag and process totals. They omit memory addresses.

Each token position needs 112 KiB for K and V across 28 layers with eight heads, 128 components per head and FP16 elements. The full cache spans 896 MiB. Linux may merge adjacent virtual memory areas. For each resident count the lower bound subtracts the entire excess mapping size and clamps at zero. The upper bound caps the count at the cache size. The driver requires a unique candidate mapping.

Timing requires sufficient huge pages on both the AVX-512 check and the AVX2 fallback. After the 4,097-token request the lower bound for B must reach 224 MiB. After 7,169 it must reach 392 MiB. These thresholds represent half the cache space for the first 4,096 and 7,168 positions. At both points A must have zero huge pages in the mapping. The timed run must meet the same conditions. A failed coverage check leaves the score and memory observations available without a speed claim.

## What is timed

The [prompt bank](../../long/serve/raw/long91-3-mapped-check.json.gz) fixes the token IDs and the points where the prompts diverge. The setup sequence per server is as follows.

| Request | Input IDs | Cached IDs | Evaluated IDs |
| --- | ---: | ---: | ---: |
| Initial prompt | 4,095 | 0 | 4,095 |
| First extension | 4,097 | 3,840 | 257 |
| Warm replay | 4,097 | 4,096 | 1 |
| Second extension | 7,169 | 4,096 | 3,073 |
| Warm replay | 7,169 | 7,168 | 1 |

Each request generates 17 greedy IDs with natural stops disabled. The two diagnostics separately compare the settings on cache reuse, token IDs, answer text and the complete vector of 151,936 FP32 scores at every output position. A diagnostic covers 12,914,560 scores per setting. These fixed-length requests measure computational agreement. They do not grade answer quality.

The timing run disables score and ID tracing. Immediately after each warm replay it issues eight pairs at that length in AB, BA, BA, AB, BA, AB, AB, BA order. The primary interval runs from delivery of the first token to delivery of the seventeenth. First-token latency, whole-request time and server-reported decode time are also available. All exclude server launch. Setup clocks show the initial prompt and both extensions separately. Memory snapshots happen between requests. Page promotion depends on memory pressure, alignment and kernel policy, and the results apply to the measured host.

## Verify the archive offline

Use Python 3.11 or later from the repository root. Keep the earlier archives in place. The [collector](collect.py) uses the [shared archive writer](../../../batching/prefix-blocks/dense/partial/collect.py) to recheck the original reports and logs. It also recounts cache work and scores, derives the coverage decision and reconstructs paired timings. Add `--complete` to require both diagnostics and, if coverage permits, the timing run. With the original Git history, `--history` checks 358 [parent files](parent.sha256) at the [measured revision](base.txt) and replays both the recorded and the regenerated patches against the [changed file](after.sha256).


~~~bash
set -euo pipefail
d=results/desktop/kv-wide/pages/huge
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_huge.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on a Linux CPU

Use the [desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp` and the bundled `qwen3-0.6b` download under `models`. The native checks require GNU-style linker wrapping, an executable temporary directory and enough address space for the sparse test. Use an otherwise idle Linux x86-64 host supporting AVX-512 VNNI and the logical CPUs above. Allow reading the child processes’ Linux `smaps` files and keep enough memory for two servers. Keep the earlier measurements in the repository. Build in a fresh directory and generate a new launch manifest because the server hash can vary with the toolchain and build path.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/pages/huge"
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
ninja -C "$s/build/linux" -j3 llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{before,after,parent,source}.sha256 "$w/"
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
python3 -BS "$d/build.py" --files "$w" --source "$s" >"$w/build.json"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
for action in prepare preflight; do
    python3 -BS "$d/huge.py" "$action" --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
done
cmd=(taskset -c 0,2,4 python3 -BuS "$d/huge.py")
args=(--pins "$w/launch.sha256" --source "$s")
f="$w/huge193"
"${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
"${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
decision=$(python3 -BS "$d/huge.py" gate --pins "$w/launch.sha256" --out "$f-check.json" --fallback "$f-avx2.json")
phases=(check avx2)
if [[ $decision == OPEN ]]; then
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    phases+=(time)
else
    [[ $decision == CLOSED ]]
    echo "Insufficient page coverage for timing"
fi
for phase in "${phases[@]}"; do
    deps=()
    if [[ $phase == time ]]; then deps=("${refs[@]}"); fi
    python3 -BS "$d/huge.py" audit --pins "$w/launch.sha256" --out "$f-$phase.json" \
        "${deps[@]}" | cmp - "$f-$phase.log"
done
~~~
