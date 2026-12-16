# Can recent expert selections save a second page check?

[Results](summary.md) · [Original measurements](raw/) · [Statistics](captures.json) · [Experiment patch](release.patch.gz)

This Linux experiment uses the [selected-layer reader](../../read-ahead.md#reading-gpt-oss-without-a-pack) on the original GPT-OSS 20B MXFP4 file. Each token selects four experts at each of 24 layers. In an earlier [64-position replay](../../mxfp4-tickets/routes/README.md), we grouped neighboring tokens into 32 disjoint pairs. Of the 3,072 experts selected at second positions, 1,366 had just been selected at the same layer. The new test asks whether the CPU can avoid checking the same pages on two consecutive tokens.

[STBLarge §4.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) discusses prioritizing expert reads. Here the CPU uses the actual routing decisions from the current and preceding tokens. The model still reads all selected weights and computes every projection. Missing pages can still fault into memory through the ordinary mapping.

## Scope

All arms use one server binary, three workers on logical Linux CPUs 0, 2 and 4, 2,048 context positions and `--weights stream-gguf --tuned-ops`. Next-layer forecasts and priority metadata reads stay off. The switch below belongs to the [measured source](source.sha256).

* **Layer** leaves `LLMCPU_RAW_RECENT` unset. It checks residency before sending advisory reads.
* **Observe** sets it to `observe`. It counts windows that could skip a residency check and still checks them. A miss means a candidate window needed a hint.
* **Active** sets it to `1`. It skips those checks and their advisory reads. It cannot count misses because it never inspects the skipped windows.

The [pilot](raw_recent.hpp) remembers only the preceding token’s expert masks and validity information. A second model context disables it. A token must follow the previous position in the same sequence on consecutive eligible graphs. An intervening major page fault, clock reversal or interval longer than 500 ms between starts rules out reuse. A previous graph must cover all 72 selected projections without any hint or fallback. If a merged run contains even one new expert, all its windows keep their checks. Each window covers at most 2 MiB, including page alignment. Unobserved page eviction remains possible.

## Score checks and timing rule

Each launch requires an exclusively locked, private, single-link model with the pinned SHA-256. Before **every** launch the [model helper](../../../../scripts/bench_gguf_reads.py) advises away only this file’s clean cached pages and verifies zero resident 4 KiB pages. The lock is advisory. Close other readers of the file. No global cache reset is used.

The [driver](recent.py) uses the [earlier control](../team/serve/team_protocol.py). Each fresh server answers the raw single token `The` twice, with prompt reuse disabled. Each answer is eight greedy tokens with EOS ignored. The second request can benefit from any pages that remain resident. The scored check requires the historical input and output ID hashes and agreement on every FP32 vocabulary score. Each token has 201,088 scores. This fixed workload tests computation and I/O. It does not evaluate writing quality.

The timing decision uses only the seven decode steps after the first token of the repeat request. Observe and active must **each** see at least 1,269,043,200 candidate bytes, one full token’s logical expert payload, across at least three of those steps. Observe must see no misses on the repeat. Active must skip at least one check. A closed gate completes the experiment at the score and coverage check. The collector then rejects timing records.

If the gate opens, time six fresh pairs in AB, BA, BA, AB, AB, BA order. A uses layer mode and B uses active mode. All pairs count regardless of the number of windows skipped during timing. Timing omits vocabulary and delivered-ID tracing. The primary interval starts when the first token of the repeat arrives and ends when the eighth arrives. Request clocks exclude client tokenization. Launch times include startup and end at the first token or the end of the first response. Ratios divide A times by B times within a pair. Combined divides the total A time by total B time. The two order columns split the median paired ratios by which arm ran first.

## Verify offline

The [build record](build.json) covers the compiler commands, generated files, header dependencies, objects and executable. The [original 357 files](parent.sha256) match the [earlier server source](../../batching/eight/gaps/command/source.sha256). Three edits and one new header give 358 files. The [fixture](fixture.cpp) checks the [published expert masks](../../mxfp4-tickets/routes/database.json) with synthetic mapped addresses and residency at four alignments. The [optimized and UBSan transcripts](native.log) are checked against an independent count of windows and payload.

Use Linux with Python 3.11 or newer from the repository root. The [collector](collect.py) reuses the [append-only archive checks](../../batching/prefix-blocks/dense/partial/collect.py). It recomputes candidate volume, thresholds, paired times and order splits. Add `--history` in a checkout with the [base revision](base.txt) to replay the patch and regenerate it independently. Add `--complete` to require all eligible reports. These checks need no GGUF.

~~~bash
set -euo pipefail
d=results/desktop/read-ahead/recent
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_recent.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use a quiet Linux host with AVX-512 VNNI, 4 KiB pages and logical CPUs 0, 2 and 4. Use the [desktop setup](../../../../DESKTOP.md#linux-x86-64) to supply the pinned llama.cpp dependency and install the GPT-OSS GGUF. Close all other users of that private model. These commands advise away this model’s pages even for the score checks. Rebuilding under another path or compiler can change the server digest. Use the fresh manifest for the new run.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/read-ahead/recent"
w=$(mktemp -d)
s=$w/src
mkdir "$s"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --forward --batch
(cd "$s" && sha256sum -c "$d/source.sha256")
for k in models .deps results; do ln -s "$PWD/$k" "$s/$k"; done
b=$s/build/linux
cmake -G Ninja -S "$s/src/desktop" -B "$b" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DLLMCPU_TEST_AVX2_ONLY=OFF \
  -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF
ninja -C "$b" -j3 llama-server fit-screen
{
    python3 -BS "$d/native.py" --source "$s"
    python3 -BS "$d/native.py" --source "$s" --sanitize
} | cmp - "$d/native.log"
cp "$d"/{parent,source,after}.sha256 "$w/"
common=(--source "$s" --pins "$w/launch.sha256")
sha=$(sha256sum "$b/bin/llama-server" | cut -c1-64)
for action in prepare preflight; do
    python3 -BS "$d/recent.py" "$action" "${common[@]}" --server-sha "$sha"
done
trial() {
    phase=$1
    shift
    out="$w/recent151-$phase"
    taskset -c 0,2,4 python3 -BuS "$d/recent.py" "$phase" "${common[@]}" \
      --out "$out.json" "$@" >"$out.log" 2>&1
    python3 -BS "$d/recent.py" audit --pins "$w/launch.sha256" --out "$out.json" "$@" | cmp - "$out.log"
}
trial check
gate=$(python3 -BS "$d/recent.py" gate --pins "$w/launch.sha256" --out "$w/recent151-check.json")
echo "$gate"
if [[ "$gate" == OPEN ]]; then trial time --proof "$w/recent151-check.json"; fi
~~~
