# Holding an additional read-only mapping of GPT-OSS 20B

[Measurements](summary.md) · [Counters and intervals](raw/resident.json.gz) · [Mapping observations](raw/mapping.json.gz) · [Transcript](raw/resident.log.gz)

The [second repeat](../repeat/summary.md) started with every file page present. Later samples found that some pages had left memory. In this test the [launcher](hold.py) maps the same GGUF read-only and computes its SHA-256 through that view before launching the [existing benchmark](../resident.py). The launcher keeps the mapping open until the entire test finishes. It performs no work on the mapped bytes during the timed requests. The two CPU servers still create their own mappings. Linux may evict file pages at any time.

This is a check of the ordinary eight-input products and the new three-row kernel under the same cache conditions. Both arms use the same extra mapping. A comparison **between** runs cannot isolate the effect of the mapping. Each row of the prompt table compares the two settings **within** one run.

## Setup

The guest has a 16 GiB memory limit and no swap. The model is a single 11.28 GiB file. We asked the operating system to discard clean cache pages of a separate compressed scratch archive before the test. We made no eviction request for the model. The first launch attempt stopped because the [initial check](initial.json) found one missing model page. No server started and no prompt was timed. Another [hash pass](read.json) then verified the GGUF and page count. The subsequent launch checked file contents through the mapping and then used the ordinary driver, including its separate full read of the file.

The [page and fault rule](../README.md#what-the-memory-measurements-establish), input IDs, scheduling, CPU masks, original server hashes and all 24 measured requests are the same as in the other instrumented runs. Two additional observations cover the opening and closing of the read-only view. The original rule uses the original 61 checks. A major fault need not imply a physical storage read, so the measurements record both.

## Verify

Keep the earlier archives in place. From the repository root on Linux, use Python 3.11 or newer. All published score and timing checks run offline.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple/prompt/resident
(cd "$d/mapping" && sha256sum --quiet -c SHA256SUMS)
python3 -BS "$d/collect.py" --history
python3 -BS "$d/repeat/repeat.py"
python3 -BS "$d/mapping/check.py"
python3 -BS "$d/mapping/test_mapping.py" -v
~~~

## Repeat

Use the [original study prerequisites](../README.md#repeat-the-measurement) with the exact measured executable and source tree at `$s`. Keep the original server and file hashes for the audit. To test a different executable, first run the original study with fresh score checks. No scratch archive is required. Read the model once before starting to allow file pages to enter memory.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple/prompt/resident
w=$(mktemp -d)
sha256sum "$s/models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf"
taskset -c 0,2,4 python3 -BuS "$d/mapping/hold.py" time --source "$s" \
    --out "$w/map.json" >"$w/map.log" 2>&1
python3 -BS "$d/mapping/hold.py" audit --out "$w/map.json" | cmp - "$w/map.log"
python3 -BS "$d/collect.py" --preflight --compare "$w/map.json"
~~~
