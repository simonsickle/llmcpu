# Repeat the two-worker score checks on a Linux build

The [original server study](../README.md) used a separate CMake output directory. The [comparison](check.py) checks a standard Linux build against those results. Each layout has its own reference. The checker accepts new executable hashes and elapsed times and requires one set of binaries across both layouts. It verifies every recorded input, source digest, setting, kernel marker, token ID, text digest and FP32 row digest. Clocks must pass the same consistency checks as before. These repeats add no performance samples.

| Comparison per layout | Coverage |
| --- | ---: |
| Fixed b13171 workload per checker | 456 positions × 49,155 scores |
| Five full live requests per server arm | 192 positions × 49,155 scores |
| Independent b13171 replay | 125 positions × 49,155 scores |

The live requests include the 509-token prompt with a 256-token microbatch. The independent checker emits continuation scores after prefill. Each first prediction is compared between the two server arms and with the earlier build. The three replay histories cover all five requests because the two shorter 15-token cases repeat the prefix of the longer completion. These checks overlap. The signatures include strict server placement for both prompt processing and generation and the observed CPU affinity of the coordinator and workers.

## Check archived records

Run from the repository root with Python 3.11 or later. The offline checks read both original reports and both rebuilt reports, the logs and the manifest. No model or server is needed.

~~~bash
d=results/desktop/granite-routing/two/model/rebuild
python3 -BS "$d/check.py"
python3 -BS "$d/test_rebuild.py"
~~~

Add `--source .` only when the exact rebuilt executables, scripts and candidate sources remain in place. A fresh build can produce new binary hashes.

## Compare a separate build

Use Linux x86-64 with AVX-512 VNNI, guest CPUs 0 and 2 available and the [desktop build dependencies](../../../../../../DESKTOP.md#linux-x86-64). Export the pinned source and apply the archived patch before building the Linux runtime and independent upstream checker. Keep the two workers and mask `0x5` unchanged.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/two/model"
work=$(mktemp -d)
src="$work/source"
out="$work/replays"
mkdir "$src" "$out"
git archive 943d59d93bc55e9f8ad86af57efa8b37784a4c678b7bdd4752187e0ff105ff3e \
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
    name="$out/rows257-scores-$layout"
    taskset -c 0,2 python3 -BuS "$d/run.py" --repo "$src" \
        --bin-dir "$src/build/linux/bin" --reference-dir "$src/build/upstream/bin" \
        --weights "$layout" --scores --out "$name.json" > "$name.log" 2>&1
done
python3 -BS "$d/rebuild/check.py" --fresh "$out" --source "$src"
~~~

The collector accepts `--archive DIR` for a one-time import of both original rebuild proofs and their logs. It refuses to overwrite an existing archive.
