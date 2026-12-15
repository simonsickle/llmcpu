# Linux rebuild comparison for Granite expert rows

The two score runs in this folder repeat the [server study](../README.md) on the normal Linux build. The original benchmark used a separate CMake build directory. This comparison checks both layouts independently and excludes all timings from the performance tables.

[The manifest](manifest.json) identifies the new executable, checker and upstream control, the original and replayed JSON bytes, and the transcripts. The [checker](check.py) validates the [source proofs](../raw/) first. Each replay must have the same source and helper hashes, settings, fixed score and winner digests, ordered request list, dispatch markers, selected IDs, text digests and per-position score hashes. The checker permits different executable digests and elapsed times. It independently checks the new clocks for consistency and requires one set of executable digests for both layouts.

| Proof per layout | Coverage |
| --- | ---: |
| Fixed b13171 stream | 456 positions × 49,155 scores |
| Full live requests per server arm | 160 positions × 49,155 scores |
| Independent upstream continuation comparison | 94 positions × 49,155 scores |

These checks overlap. The independent replay checker emits continuation vectors after prefill. The first prediction of each request is compared between the two server arms and against the earlier server build. Each server request has a fresh prompt and greedy sampling with fixed output length. Switching between mapped and repacked weights can change the answer.

## Check archived records

Use Python 3.11 or later from the repository root. The commands read no GGUFs and launch no server.

~~~bash
d=results/desktop/granite-routing/model/rebuild
python3 -BS "$d/check.py"
python3 -BS "$d/test_rebuild.py"
~~~

Add `--source .` only when the original rebuilt scripts, patched files and three executable files are present. A fresh link may produce different binary hashes.

## Produce a separate replay

Use a Linux x86-64 CPU with AVX-512 VNNI, CPUs 0, 2 and 4 available, and the [desktop build prerequisites](../../../../../DESKTOP.md#linux-x86-64). The following exports the pinned release inputs and builds the normal Linux runtime and upstream control separately. Keep all output paths fresh.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/model"
work=$(mktemp -d)
src="$work/source"
out="$work/replays"
mkdir "$src" "$out"
git archive 25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178 \
    scripts src/desktop tests | tar -x -C "$src"
gzip -dc "$d/../candidate.patch.gz" | patch -d "$src" -p1
python3 -BS "$d/archive.py" --source "$src"
(cd "$src" && JOBS=3 bash scripts/build_desktop.sh)
cmake -S "$src/src/desktop" -B "$src/build/upstream" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build "$src/build/upstream" --target check-desktop-logits --parallel 3
python3 "$src/scripts/fetch_desktop.py" granite-moe
for layout in mapped repack
do
    name="$out/rows55-scores-$layout"
    taskset -c 0,2,4 python3 -BuS "$d/run.py" --repo "$src" \
        --bin-dir "$src/build/linux/bin" --reference-dir "$src/build/upstream/bin" \
        --weights "$layout" --scores --out "$name.json" > "$name.log" 2>&1
done
python3 -BS "$d/rebuild/check.py" --fresh "$out" --source "$src"
~~~

The optional import operation `--archive DIR` checks both pairs before writing the original rebuild evidence. It refuses replacement of an existing archive.
