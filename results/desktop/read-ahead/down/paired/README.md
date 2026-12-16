# Paired GPT-OSS layer-reader timings

This [controller](run.py) compares the ordinary synchronous layer reader (A) with the [deferred down projection](../README.md) (B). Both arms use the same immutable Linux executable. Only B sets `LLMCPU_RAW_DOWN=split`. The per-section clocks are disabled. The candidate still writes one short trace per graph to verify dispatch, including a zero count on the tiny control. The [diagnostic study](../live/README.md) uses different controls and enables the internal clocks.

Every launch uses the 11.28 GiB GPT-OSS 20B MXFP4 GGUF, three CPU workers on CPUs 0, 2 and 4, `--weights stream-gguf`, a 2,048-token context and zero GPU layers. The runner uses the local launcher, disabled prompt caching, no model warmup, and two sequential eight-ID responses on the same server. It checks the effective command, CPU flags and main process affinity.

## Prerequisites

The runner requires [the exact measured binaries](../live/receipts/binaries.sha256), the matching native source tree from the [diagnostic build](../live/build.json) and three cold proof records.

1. A 456-position checker run matches the archived reference on all 91,696,128 FP32 results per arm. The split arm must record completed deferred submissions.
2. A 16-step checker replay matches 3,217,408 FP32 results per arm. None of the singleton calls may qualify.
3. A three-way comparison of the requested prompt matches every output-ID digest and logical byte count. The first code and short requests must exercise deferred work. Both tiny requests must have zero eligible calls.

The protocol replays each proof and its matching console log. It pins their individual SHA-256 digests, the launcher controls, sources and GGUF. It checks both output digests and all 16 graph traces per timed server. The timed process does not compute full score hashes.

## Timing and costs

The first arm in consecutive pairs follows A B B A, then B A A B. Each pair contains two fresh servers, one at a time. Every cold launch verifies zero model-file pages in the Linux page cache. The repeat leaves those pages under OS control. The fixed eight tokens ignore EOS. These measurements do not grade the answer.

- Setup runs from launcher entry until the server is ready. Launch to first ID and launch to last include setup and tokenization. Request TTFT and request completion exclude startup. After-first time subtracts TTFT from the measured request interval. The repeat is a second uncached request to the same server.
- For each time metric, divide A by B within a pair. A ratio above one favors B. The report contains medians, wins, both order splits, ratios of total times and ratios of adjacent pairs summed by arm. In each adjacent group, both orders are represented. The four-pair records form the first half of an eight-pair extension and cannot be counted twice.
- Process read bytes and faults cover the server's activity at ready, through first completion and through both requests. The individual request counters exclude the inter-request gap. Advisory bytes count the logical payload of requested expert windows. The OS can coalesce or ignore advice. Counter deltas are B minus A within a pair. This is a single-host cold-cache comparison and establishes no RAM-limit threshold.

## Reproduction

Use Python 3.11 or later on Linux from the repository root. The offline tests need the original helper scripts and [diagnostic proofs](../live/manifest.json). Add `--history` for a later checkout with the original Git history. A separate `--proof-root DIR` can supply the original uncompressed captures and matching logs.

~~~bash
d=results/desktop/read-ahead/down/paired
python3 -BS "$d/test_protocol.py" --history
~~~

For fresh timings, use an isolated source root containing the candidate release, its models and reference files. The exact server and checker must be available in `$repo/build/linux/bin`. Close other readers first. Before each cold launch the original reader verifies file identity and ownership, takes a nonblocking exclusive advisory lock and requests cache eviction of the named GGUF only. It rejects any pages left resident. A different build needs independent proofs and separate identities.

~~~bash
set -eu
: "${repo:?Set repo to the matching diagnostic source root}"
bin="$repo/build/linux/bin"
out=$(mktemp -d)
python3 -BS "$d/run.py" preflight --repo "$repo" --bin-dir "$bin"
for task in code short tiny
do
    first="$out/demand75-pairs4-$task"
    final="$out/demand75-pairs8-$task"
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/run.py" run --drop-gguf --repo "$repo"
         --bin-dir "$bin" --prompt "$task")
    "${cmd[@]}" --pairs 4 --out "$first.json" > "$first.log" 2>&1
    "${cmd[@]}" --pairs 8 --prior "$first.json" --out "$final.json" > "$final.log" 2>&1
    python3 -BS "$d/run.py" audit --repo "$repo" --out "$first.json" | cmp - "$first.log"
    python3 -BS "$d/run.py" audit --repo "$repo" --prior "$first.json" --out "$final.json" | cmp - "$final.log"
done
~~~

An extension refuses any changed proof, settings, original row or previous report digest. A failure during measurement writes a separate rejection file. Pick a new output path for a retry.
