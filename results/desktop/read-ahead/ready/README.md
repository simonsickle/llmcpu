# Can a CPU compute ready experts while other weights arrive?

[Measurements](summary.md) · [Capture hashes and statistics](captures.json) · [Source and executable identities](launch.sha256) · [Experimental patch](release.patch.gz)

[STBLarge §4.3](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) motivates overlapping computation with storage reads. This Linux CPU experiment keeps the [current-layer reader](../../read-ahead.md#reading-gpt-oss-without-a-pack) on GPT-OSS 20B. It tests whether the first projection of a layer has both resident and nonresident experts during single-token decoding.

## Schedule

Each of 24 layers selects four of 32 experts for each input token. The [classifier](raw_ready.hpp) reuses the Linux page-residency checks that already precede read advice. It marks an expert ready only when **every page** of its first projection is present, including any page shared at an expert boundary. A mixed layer has one to three ready experts. A route classified as having none ready can still have some resident pages.

All settings use the same three CPU workers, the same MXFP4 GGUF and the same 72 selected projections per graph. The launcher requests `--weights stream-gguf --tuned-ops`. Layer demand is on. Next-layer guesses and metadata priority stay off.

- **Layer** leaves `LLMCPU_RAW_READY` unset. All workers visit the selected experts in the ordinary order.
- **Observe** sets it to `observe`. The classifier records residency and leaves the order unchanged.
- **Active** sets it to `1`. In a mixed layer, worker zero starts with the experts missing pages. The other two workers start with the ready experts. Each worker visits all four selected experts. The first row ticket for each worker and the counters for subsequent tickets remain unchanged. The existing barrier publishes the order to the workers.

The kernels keep their original arithmetic. The reordered count measures plans prepared for mixed routes. It does not measure worker overlap or the eventual sequence of page faults. The [native test](native.py) includes synthetic page windows, invalid classifications, disabled switches and real GGML graphs with controlled expert orderings. See the [native log](native.log) and [build receipt](build.json).

## Deciding whether to time the schedule

The [controller](ready.py) reuses the [one-token workload and exact output digests](../team/serve/team_protocol.py) from earlier experiments. Three fresh servers each process the raw prompt `The` twice, using a 2,048-token context with prompt reuse disabled. The first and repeat requests each generate eight greedy IDs with EOS ignored. This is a fixed-work test. It does not grade an answer. All three settings must match the earlier token hashes and selected expert bytes, and match the new layer control on every full FP32 vocabulary digest. Each position has 201,088 scores.

Timing is conditional on a rule applied before measuring speed. The first token consumes the single input ID. Its subsequent seven decoding steps give 168 layer selections. **Observe and active must each find at least 24 mixed selections spread across at least three decoding steps** on the first request. This threshold asks for at least one full token’s worth of opportunities distributed over multiple steps. It is a screening heuristic. If the condition fails, the score and coverage records close the study. The [collector](collect.py) accepts that result as complete and rejects any timing run.

If the gate opens, A is layer and B is active. The driver launches six pairs in AB, BA, BA, AB, AB, BA order. It keeps every accepted launch, including launches with little or no mixed residency. These runs omit score and delivered-ID tracing but retain the active schedule counters. The primary interval is elapsed time between receipt of the first and eighth tokens of the first request. The other measures include the separate setup and repeat behavior. Only launch intervals include server startup. Request intervals omit tokenization by the benchmark client. Ratios are A time divided by B time within a pair. Combined divides total A time by total B time.

Before **each** server launch the [owned-file helper](../../../../scripts/bench_gguf_reads.py) requires an exclusively locked, private, single-link model file with matching SHA-256 and verifies zero resident 4 KiB pages after advising away that file. No system-wide cache operation is used. The lock is advisory. The repeat does not evict pages. It can reuse whatever remains in memory. Page residency is a snapshot before advice. A missing page may arrive before a worker needs it. These counts cannot establish time spent waiting for I/O. Host and storage caches can remain warm.

## Offline verification

The launcher starts with the [352 historical source paths](../../batching/prefix-blocks/dense/partial/launch.sha256) and checks `scripts/table_prompts.py` and `tests/test_table_prompts.py` against their [published hashes](../../batching/prefix-blocks/dense/long/focus/after.sha256). Adding `src/desktop/raw_ready.hpp` gives 355 paths, or 358 with all three gap scheduler files. It checks every path, excluding the server and driver from these counts.

Use Python 3.11 or newer from the project root. Add `--history` to the collector in a checkout containing the [base revision](base.txt). It compares the parent source hashes and independently applies the [generator](patch.py) and archived patch. Add `--complete` to require either a closed gate or all six pairs.

~~~bash
set -euo pipefail
d=results/desktop/read-ahead/ready
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_ready.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use a quiet Linux host with AVX-512 VNNI, 4 KiB pages and logical CPUs 0, 2 and 4. Use the [desktop setup](../../../../DESKTOP.md#linux-x86-64) to supply the pinned llama.cpp dependency and install the GPT-OSS GGUF. Close all other users of that private model. These commands advise away this model’s pages even for the score checks. Rebuilding under another path or compiler can change the server digest. Use the fresh manifest for the new run.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/read-ahead/ready"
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
ninja -C "$b" -j3 llama-server
python3 -BS "$d/native.py" --source "$s"
cp "$d"/{parent,source,after}.sha256 "$w/"
common=(--source "$s" --pins "$w/launch.sha256")
sha=$(sha256sum "$b/bin/llama-server" | cut -c1-64)
for action in prepare preflight; do
    python3 -BS "$d/ready.py" "$action" "${common[@]}" --server-sha "$sha"
done
trial() {
    phase=$1
    shift
    out="$w/ready138-$phase"
    taskset -c 0,2,4 python3 -BuS "$d/ready.py" "$phase" "${common[@]}" \
      --out "$out.json" "$@" >"$out.log" 2>&1
    python3 -BS "$d/ready.py" audit --pins "$w/launch.sha256" --out "$out.json" "$@" | cmp - "$out.log"
}
trial check
gate=$(python3 -BS "$d/ready.py" gate --pins "$w/launch.sha256" --out "$w/ready138-check.json")
echo "$gate"
if [[ "$gate" == OPEN ]]; then trial time --proof "$w/ready138-check.json"; fi
~~~
