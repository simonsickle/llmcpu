# GPT-OSS 20B prompt processing with Linux file-cache observations

[Results](summary.md) · [Observations and timings](raw/resident.json.gz) · [Log](raw/resident.log.gz) · [Statistics](captures.json)

The [first comparison](../summary.md) used mapped weights. The optional three-row MXFP4 kernel won five of six prompt-processing pairs at 767 tokens and three of six at 128. That run did not measure how much of the 11.28 GiB model was in the page cache. This follow-up repeats the comparison with more room for cached weights and records the page counts around every request.

The runs are separate. The pilot supplies the original timing results, [launch manifest](../launch.sha256), [build record](../build.json), [AVX-512 score check](../raw/mx205-check.json.gz) and [AVX2 check](../raw/mx205-avx2.json.gz). Relative performance is calculated **within each run**. Differences between runs can also reflect scheduling, changes in system load and the extra work between requests.

## What stays fixed

The [wrapper](resident.py) invokes the original [request driver](../prompt.py) with its original executable, model digest, input IDs and sampling settings. Two local servers share logical CPUs 0, 2 and 4. A uses the ordinary mapped MXFP4 path. B enables `LLMCPU_MX_TRIPLE=1` for [eligible expert products](../README.md#which-products-change). A first-use message confirms that the kernel ran in B. It gives no count of its later uses.

Both settings first process 16, 128 and 767 tokens. Timing covers six pairs at 128 followed by six at 767, in AB, BA, BA, AB, AB, BA order for each length. The servers alternate handling requests and each uses one slot and a 512-token microbatch. Every prompt is evaluated from scratch. Each response contains eight greedy tokens. The follow-up verifies all input, output and text digests against the pilot and reuses its vocabulary score checks. Score tracing is off during timing.

The primary interval is server prompt time. The client measures the wait from HTTP submission to the first streamed token, the subsequent seven token arrivals and the complete request. The server also reports decode time. Model hashing, startup, warm-up requests and memory probes are outside the recorded intervals. The order columns report medians for the three pairs in which A or B ran first.

## What the memory measurements establish

* The launch estimate starts with the cgroup v2 memory limit and subtracts anonymous memory, shared memory and kernel usage excluding reclaimable slab. It requires the file size rounded to 4 KiB pages plus 576 MiB of headroom. This estimate treats other filesystem cache as reclaimable.
* Hashing the entire GGUF reads it into the page cache. The wrapper requires all 2,956,438 pages to be present immediately afterward. It checks file ownership because Linux can mask `mincore` results on files the caller does not own. The probe uses private 64 MiB mappings without accessing the mapped data.
* Each of the 30 requests has a before and after sample. The wrapper records file pages present, cgroup memory and events, and both server processes' page faults, CPU ticks and storage reads. The table counts major faults and bytes read by the active server during each request, grouped by length and setting. The overall totals span both servers from the first to the final sample, including gaps. These counters include activity beyond the GGUF.
* A run qualifies as full only if every page is present at all 61 checks and both servers together incur zero major faults over the sampled span. Once the initial check passes, partial coverage is reported and all pairs are retained. Even complete samples cannot prove continuous residency. The probe neither locks pages in RAM nor establishes that the CPU caches contain the weights.

## Verify offline

Run from the repository root with Python 3.11 or later. Keep the pilot and its dependencies in place. The [collector](collect.py) checks all pilot file digests, replays its original archive and independently recomputes work, request order, paired clocks and memory counts. Use `--history` with the original Git history to verify the source and patch as well. These commands require no model or compiled server.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple/prompt/resident
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/collect.py"
python3 -BS "$d/test_resident.py" -v
python3 -BS "$d/test_collect.py" -v
~~~

## Repeat the measurement

Use the [original build](../README.md#repeat-on-linux) and a model owned by the caller on Linux with 4 KiB pages, a numeric cgroup v2 memory limit and readable process accounting. Set `s` to the patched tree. Reusing the pilot's score checks requires an exact match with its source and binary digests. Compiler and build-path differences can change the executable. A different binary needs its own score checks before its results can be compared.

The preflight prints the estimated budget. The timing command enforces it. Run on an otherwise idle AVX-512 VNNI machine with CPUs 0, 2 and 4 available. The command writes an outer report, an original timing record with suffix `.trial.json` and a console transcript. The archive stores the timing record inside the outer report. The collector checks that it reproduces the original bytes.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple/prompt/resident
w=$(mktemp -d)
python3 -BS "$d/resident.py" preflight --source "$s"
taskset -c 0,2,4 python3 -BuS "$d/resident.py" time --source "$s" \
    --out "$w/run.json" >"$w/run.log" 2>&1
python3 -BS "$d/resident.py" audit --out "$w/run.json" | cmp - "$w/run.log"
python3 -BS "$d/collect.py" --preflight --compare "$w/run.json"
~~~
