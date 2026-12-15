# Granite expert rows on two CPU workers

Two workers reproduced all **319,488 FP32 outputs** of the original b13171 kernels across 48 synthetic cases. The [guard](guard.cpp) verified each worker's output separately, then repeated the full comparison with concurrent calls. It observed exactly four complete experts per worker, including when the input IDs were out of order. The same test passed at three and four workers with their existing schedules.

| Workers | Isolated pieces | Gate or up conversions | Down conversions | Hints | Declines in active run | Disabled declines |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 384 | 72 | 480 | 96 | 2,476 | 208 |
| 3 | 480 | 108 | 600 | 96 | 2,970 | 312 |
| 4 | 384 | 144 | 480 | 96 | 3,464 | 416 |

The conversion and hint columns include both passes. Each worker count has 18 gate or up cases and 30 down cases. All 9,846 declines across the three worker counts left the destination untouched, issued no hint and performed no Q8_K conversion. The Linux guard ran with CPU affinity restricted to one logical CPU. Its concurrent calls exercise thread interleaving. See the [model experiment](../model/README.md) for timing on separate cores.

## Assignment and arithmetic

The [candidate patch](../candidate.patch.gz) adds the two-worker case to the existing AVX-512 VNNI option. It requires `LLMCPU_GRANITE_ROWS=1` and `LLMCPU_STOCK=0`. Each worker validates all eight unique IDs from 32 experts and sorts them by physical matrix. Worker zero handles positions zero through three. Worker one handles positions four through seven. The original rank selects the output column and the input column for a down projection. Each worker reuses its gate or up activation for all four products.

Three workers continue to split the sorted list on 16-row boundaries. Four workers continue to take two complete experts apiece. The [offline tests](test_schedule.py) enumerate the resulting groups and check the independent formula for their owners. The [72 projections per Granite step](../../README.md) give the following modeled counts when every projection takes this path.

| Workers | Pieces per projection | Conversions per gate or up | Conversions per down | Total conversions | FP32 elements converted |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 8 | 2 | 8 | 288 | 196,608 |
| 3 | 10 | 3 | 10 | 384 | 270,336 |
| 4 | 8 | 4 | 8 | 384 | 294,912 |

There are 48 gate or up projections with one 1,024-element column each and 24 down projections with eight 512-element columns each. The ordinary shared activation path converts 147,456 elements across those projections. Two private copies of each gate or up activation add 49,152 elements. The direct path skips the ordinary wait for the shared conversion. The effect on speed depends on both costs and on how work is distributed.

## How the guard checks the result

Each of six ID lists runs against raw Q4_K gate or up, raw Q4_K down and raw Q6_K down in both CPU and CPU_Mapped buffers. Both Q4_K shapes also run with the actual CPU_REPACK x8 conversion. CPU_Mapped wraps memory through GGML's mapped-pointer API. No model file is required. The ID lists cover all 32 values in ascending, descending and mixed orders. Activations include tied peaks, all-zero inputs and zero-filled 256-value blocks. Q6_K weights include both signed scale extremes.

The guard compares original and current quantizers and the matching original and current dot or x8 matrix kernels for each layout. It finds each rank's physical position independently by counting smaller IDs. In a flattened list of `G` groups of 16 rows, the owner of group `g` is `((g+1)*workers-1)//G`. For each isolated worker, all owned rows must match the reference bit for bit. All other rows and the outer guards must retain their sentinels. The concurrent pass checks the complete output and both guards again.

A GNU linker wrapper in the test executable records the Q8_K source columns for each worker and forwards to the original conversion. Both passes check the number and order of these calls. Only worker zero may invoke the hint, which must identify both tensors and supply the right counts for all 32 experts.

The guard exercises out-of-range, missing and duplicate IDs, wrong types and dimensions, invalid strides, layout mismatches, null data, scaling, verification flags, prepared records and invalid worker indices. It also checks worker counts 1, 5, 6, 7, 8, 9, 12, 16, 24, 32 and 64. The [control script](check.sh) launches thirteen separate disabled processes at each supported count. These restrict the instruction set, request stock or alternate paths, disable pairs, or supply missing or malformed settings. The final two unlabeled controls omit the activation and stock settings respectively.

## Verify the captures

The [manifest](manifest.json) pins the [base revision](https://github.com/simonsickle/llmcpu/commit/943d59d93bc55e9f8ad86af57efa8b37784a4c678b7bdd4752187e0ff105ff3e), uncompressed patch, candidate tree, source inputs, static libraries and test executable. The [raw captures](raw/) preserve the original console log, three active traces and two checksum lists in gzip form. The verifier treats the recorded absolute paths as labels. It checks the source fingerprints, required kernels, real repack messages, conversion and output totals, hints, decline counts and exact control order. Computing the actual FP32 values again requires the native test.

Use Python 3.11 or later from the repository root.

~~~sh
d=results/desktop/granite-routing/two/native
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS -m unittest discover -s "$d" -p 'test_*.py'
~~~

## Repeat on Linux

Use x86-64 with AVX-512 VNNI, GNU C++ 14.2, GNU ld and the [desktop build tools](../../../../../DESKTOP.md#linux-x86-64). These commands export the base and validate its source before and after applying the staged patch. New compiler or build paths can change library and executable hashes. Each fresh executable is checked against its own receipt.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/two/native"
base=943d59d93bc55e9f8ad86af57efa8b37784a4c678b7bdd4752187e0ff105ff3e
work=$(mktemp -d)
src="$work/source"
g="$work/guard"
mkdir "$src"
git archive "$base" src/desktop scripts tests | tar -x -C "$src"
cd "$src"
python3 -BS "$d/verify.py" --base "$src"
gunzip -c "$d/../candidate.patch.gz" | git apply -
python3 -BS "$d/verify.py" --source "$src"
JOBS=3 bash scripts/build_desktop.sh
bash "$d/build.sh" "$src" "$src/build/linux" "$g" > "$work/guard.log"
bash "$d/check.sh" "$g" >> "$work/guard.log"
cp "$work/guard.log" "$g/guard.log"
python3 -BS "$d/verify.py" --source "$src" --fresh "$g"
~~~

To match the original guard affinity where CPU 1 is available, prefix both guard shell commands with `taskset -c 1`.
