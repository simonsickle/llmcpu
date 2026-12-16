# Repeating the GPT-OSS cache measurements with more available RAM

[Timings and memory observations](summary.md) · [Raw capture](raw/resident.json.gz) · [Replay](repeat.py)

The [first repeat](../summary.md) began with the whole model in memory. By the end of its warm-up sequence some file pages were missing. For this run, moving a compressed archive of earlier build files out of shared memory freed another 185 MiB. The Linux VM and its 16 GiB limit stayed the same.

A [first read](read1.json) and [second read](read2.json) of the entire model checked the file digest and counted file pages with the same Linux `mincore` probe used by the [driver](../resident.py). The second pass saw the entire file present. The driver then hashed the model again and applied the [same residency rule](../README.md#what-the-memory-measurements-establish) before and during the timed study. All three reads preceded server startup. The caches were never locked.

Both CPU configurations use the [same model, server and measured settings](../../README.md). Setting A uses the usual eight-input products. Setting B can use groups of sixteen for eligible experts. Every prompt is computed from scratch. These timings measure the work done by two already-running servers that take turns responding. They exclude tokenization, startup, all checks of model pages and the six warm-up requests.

Compare A and B **within each run**. The table includes all runs to show how much the speed ratios vary. This series is not a controlled comparison of memory sizes. File residency was observed at specific times. Scheduling, storage and host activity can also vary.

## Replay

From the repository root on Linux with Python 3.11 or newer, use the following commands. The [original collector](../collect.py) validates the earlier study, recalculates cache counts, checks the original console transcript and verifies the paired clocks. The replay also compares every request and response with both previous runs.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple/prompt/resident
(cd "$d/repeat" && sha256sum --quiet -c SHA256SUMS)
python3 -BS "$d/collect.py" --history
python3 -BS "$d/repeat/repeat.py"
~~~

To run the comparison on the original installation, follow the [repeat instructions](../README.md#repeat-the-measurement), with sufficient file cache available. Before launch, read the GGUF twice with `sha256sum` to reproduce the extra reads. The [measured driver](../resident.py) still enforces the page check after its own read. A different installation requires new score checks for its own binary.
