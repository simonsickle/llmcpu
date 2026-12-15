# Granite singleton expert guards

All 48 cases passed on a three-worker AMD EPYC 9V74 Linux VM. The isolated worker check covered 319,488 FP32 outputs, then the concurrent check reproduced those same outputs. All 96 hints matched the selected experts. The guard rejected 1,618 unsupported worker calls with output and hints untouched. Thirteen separate disabled launches rejected another 312 calls.

The [native test](guard.cpp) calls `llmcpu_direct_experts` as a standalone GGML consumer. It uses synthetic inputs and requires no model. All inputs have a single token, eight expert IDs selected from 32, and the actual Granite dimensions. Six different expert lists cover all 32 ID values. They include sorted, descending and scrambled orders. Some activations have tied peaks, an entire zero input or an all-zero 256-value block.

| Weights | Width | Rows | Input columns | Buffers |
| --- | ---: | ---: | ---: | --- |
| Q4_K gate or up | 1,024 | 512 | 1 | CPU, CPU_Mapped, CPU_REPACK |
| Q4_K down | 512 | 1,024 | 8 | CPU, CPU_Mapped, CPU_REPACK |
| Q6_K down | 512 | 1,024 | 8 | CPU, CPU_Mapped |

The CPU_Mapped buffer wraps ordinary memory through GGML’s mapped-pointer API. It exercises the buffer contract without file I/O. The CPU_REPACK buffer is allocated and populated through GGML’s backend, which physically repacks the Q4_K bytes for the host x8 path. Each reference uses its own layout. The test calls the original b13171 Q8_K quantizer and the matching original vector dot or x8 matrix kernel. It also compares these reference results against the existing direct CPU primitives.

## Independent worker coverage

Each worker runs alone on an output filled with sentinels. For a selected rank, count how many IDs in the list are smaller. This gives its position among the physical matrices without duplicating the candidate’s sorting code. If `g` indexes a 16-row group in this order and `G` is the total number of groups, its owner is `((g+1)*3-1)//G`. Every owned row must match its reference bit for bit. Other rows and both outer guards must retain their sentinels. Worker zero must be the sole caller of the hint hook. All 32 selection counts and both tensor pointers are checked. After the isolated checks, three concurrent calls populate one output matrix, which must also match the reference and both guards.

The eight layout and shape combinations across six ID lists produce 48 cases, 319,488 output scores and 480 contiguous strips in the isolated-worker check. These counts describe the observed output span, without instrumentation of internal kernel calls. The concurrent checks cover the same 319,488 scores again. Both passes together require 96 hints. The single-worker calls run in the order 2, 0, 1.

Invalid controls include duplicate IDs, missing or out-of-range IDs, unexpected dimensionality, layouts, types, strides and worker counts, null data, scaling, prepared records and active verification. Every decline must leave the entire output untouched and send no hint. Descriptors themselves are valid objects. The separate disabled processes check stock, restricted ISA, disabled pair scheduling, explicit alternative direct modes, missing and malformed activation options. Disabled runs use the same allocation APIs but skip weight population.

## Verify offline

The [manifest](manifest.json) pins the tested [base revision](https://github.com/simonsickle/llmcpu/commit/25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178), the decompressed [candidate patch](../candidate.patch.gz), the resulting source tree and the guard’s source, static libraries and executable. The [original console output](raw/guard.log.gz), [active trace](raw/active.log.gz), [build inputs](raw/inputs.sha256.gz) and [executable fingerprint](raw/guard.sha256.gz) are lossless gzip copies. The pathnames in them refer to the original test machine. The verifier reads them as recorded names without resolving those paths.

The script checks captured fingerprints, active markers, real x8 repack messages, per-shape arithmetic, output coverage, hints, control order and the full transcript. The offline tests check the inverse worker mapping and deliberately change records to exercise the verifier. The archive contains totals and traces. Running the test binary again is required to independently compute the individual FP32 values.

Run from the repository root with Python 3.11 or later.

~~~sh
d=results/desktop/granite-routing/native
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS -m unittest discover -s "$d" -p 'test_*.py'
~~~

## Repeat the native test

Use Linux x86-64, GNU C++ 14.2, the [desktop build tools](../../../../DESKTOP.md#linux-x86-64) and a host supporting AVX-512 VNNI. The recorded candidate used an independent CMake tree built from the base plus the staged patch. These commands export the same sources into an empty temporary directory. A new compiler or build directory can change binary digests. The verifier checks the new executable against its own receipt and the guard sources against the archived hashes.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/native"
base=25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178
work=$(mktemp -d)
source_tree="$work/source"
g="$work/guard"
mkdir "$source_tree"
git archive "$base" src/desktop scripts tests | tar -x -C "$source_tree"
cd "$source_tree"
gunzip -c "$d/../candidate.patch.gz" | git apply -
python3 -BS "$d/verify.py" --source "$source_tree"
JOBS=3 bash scripts/build_desktop.sh
bash "$d/build.sh" "$source_tree" "$source_tree/build/linux" "$g" > "$work/guard.log"
bash "$d/check.sh" "$g" >> "$work/guard.log"
cp "$work/guard.log" "$g/guard.log"
python3 -BS "$d/verify.py" --source "$source_tree" --fresh "$g"
~~~

The disabled control transcript prints the first eleven option values, followed by two unlabeled launches. Those final launches omit the activation and stock settings respectively. The [script](check.sh) constructs each environment from scratch. The stock and AVX2 controls test admission on the same CPU. They do not time a different processor.
