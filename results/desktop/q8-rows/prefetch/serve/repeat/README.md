# Repeating the comparison in reverse order

[Results](summary.md) · [Decision rule](../../../../q8-rows.md#rule-for-the-repeat) · [Statistics](counts.json) · [First trial](../README.md)

The mapped trial ran before the trial with repacking allowed. The prefetch results varied between those trials. Both used the Q8_0 kernels and neither reported a repacked model buffer. To check how well the results repeat, we ran the same two sets of measurements again, this time starting with repacking allowed. Each set launched the four servers afresh. The commands executed sequentially. Within each set, the four loops followed exactly the same balanced order as before.

The [rule and checker digest](https://github.com/simonsickle/llmcpu/commit/cbcccdd240a385f3a37ba715649fc6247c327aa02dffeceb0b5e52be871e1874) were published after the first two sets and before the repeats. They apply to unrolling alone as well as both hints. The checks use all four sets and compare each candidate with the original loop. The table also compares each hint directly with the unrolled loop. These are repeated timings of two questions on one Linux host with three workers. Variation in the first-token measurements can include work outside the single-input kernel.

## Verify all measurements

The [checker](repeat.py) verifies the first archive, including the original 16 diagnostic runs, all 16 complete vocabulary and token traces and the original measurements. It runs the same driver and collector checks against the new captures. It requires the same server binary, source tree, launch settings and both original score checks per weight option. A second calculation adds up the timings from each arrival clock and checks the order of all four sets using the host's monotonic clock.

From the repository root with Python 3.11 or newer, run these commands. No model or server is needed.

~~~bash
set -euo pipefail
d=results/desktop/q8-rows/prefetch/serve/repeat
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/../collect.py" --complete
python3 -BS "$d/test_repeat.py" -v
python3 -BS "$d/repeat.py"
~~~

## Run new measurements

Follow the [first trial](../README.md#repeat-on-linux) from a fresh build through both original timing runs. In the same shell on the same idle machine, repeat those timings in reverse order. These commands use the same source directory, server, weight files, launch manifest, score checks and `cmd` array from the first trial.

~~~bash
mkdir "$w/repeat"
for key in repack mapped; do
    proof="$w/hint206-$key"
    dest="$w/repeat/$key"
    refs=(--proof "$proof-check.json" --fallback "$proof-avx2.json")
    "${cmd[@]}" time --model "$key" --source "$s" --pins "$p" "${refs[@]}" \
        --out "$dest.json" >"$dest.log" 2>&1
    python3 -BS "$d/stream.py" audit --pins "$p" --out "$dest.json" "${refs[@]}" | cmp - "$dest.log"
done
~~~

Each log prints the median paired generation ratio of the three alternatives. The first trial's [driver](../stream.py) also records each ratio in `summary.total` in the corresponding JSON file. Keep new captures separate. The published four-set comparison requires the original binary hashes and a single uninterrupted monotonic clock for all sets.
