# Granite expert checks at three and four workers

The [direct GGML test](guard.cpp) matched the original b13171 kernels on all 48 cases at each worker count. Each run checked 319,488 FP32 outputs with workers called individually, then repeated the comparison with concurrent calls. Four workers each handled exactly two complete experts. Three workers kept the earlier split into 16-row groups.

| Workers | Pieces in the isolated pass | Gate or up conversions | Down conversions | Hints | Declined calls | Extra disabled calls |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 480 | 108 | 600 | 96 | 2,186 | 312 |
| 4 | 384 | 144 | 480 | 96 | 2,680 | 416 |

The conversion and hint columns cover both passes. The measured mix contains 18 gate or up cases and 30 down cases. This Linux correctness test was pinned to one logical CPU. The concurrent calls exercise overlapping thread lifetimes. They provide no timing or scaling evidence. See the [model tests](../model/README.md) for the separate server workload.

## What changed

The [candidate](../candidate.patch.gz) extends the existing AVX-512 VNNI option to four workers. It requires both `LLMCPU_GRANITE_ROWS=1` and `LLMCPU_STOCK=0`. Each worker validates eight unique expert IDs from 32 and sorts the selection by physical ID. Worker `i` takes sorted positions `2*i` and `2*i+1` for four workers. Input columns and output rows retain the original rank. Both schedules use the existing quantizers and dot products.

For a singleton step with all [72 Granite projections](../../README.md) eligible, the expected work differs from the synthetic test mix.

| Workers | Pieces per projection | Gate or up conversions per projection | Down conversions per projection | Total conversions | FP32 input elements converted |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 10 | 3 | 10 | 384 | 270,336 |
| 4 | 8 | 4 | 8 | 384 | 294,912 |

Each of 48 gate or up projections reuses a 1,024-element activation within each worker. Each of 24 down projections converts a 512-element activation per contiguous piece. Four workers save 48 conversions on down projections and add 48 wider conversions elsewhere. These are calculated counts assuming every projection takes this route. The [offline test](test_schedule.py) checks the arithmetic and enumerates 16-row groups. One and two workers could keep all experts intact. With five workers the same rule would split four of the eight experts, giving 12 pieces per projection. Those worker counts remain excluded.

## What the guard checks

* The eight cases per expert list use CPU and CPU_Mapped buffers for Q4_K gate or up, Q4_K down and Q6_K down, plus CPU_REPACK for both Q4_K shapes. The mapped API wraps existing memory. The repacked case runs the actual backend x8 conversion. No model file is needed.
* Six expert lists cover all 32 ID values, including ascending, descending and scrambled selections. Inputs include tied peaks, all-zero activations and zero-filled 256-element blocks. Q6_K includes signed scale extremes. Each reference uses its own layout's original Q8_K quantizer and raw or x8 kernel, with a second comparison against the current primitives.
* For each output rank, counting smaller selected IDs gives its physical position without copying the scheduler's sort. Group `g` in a flattened list of `G` groups belongs to worker `((g+1)*workers-1)//G`. Every owned row must equal the reference byte for byte. Every other row and both outer guards must retain their sentinels. After isolated checks, all workers write one shared output and the guard checks that entire result again.
* Only the test binary wraps `ggml_get_type_traits_cpu` with GNU ld. The probe records the actual Q8_K input columns in thread-local storage before invoking the original conversion. Each worker must match the expected sequence. Worker zero alone must issue the hint, with both tensor pointers and the correct counts for all 32 experts.
* Malformed cases cover duplicates, missing and out-of-range IDs, types, layout flags, strides, dimensions, null data, scaling, verification state, invalid worker indices and worker counts 1, 2, 5, 6, 7, 8, 9, 16 and 32. A decline must write no output, quantize no activation and issue no hint. Tensor descriptors remain allocated.
* Thirteen additional processes at each worker count test stock, restricted ISA, disabled pairs, competing direct options and missing or malformed settings. The [control script](check.sh) starts each process with a clean environment. Its final two unlabeled controls per worker count omit the activation and stock settings respectively.

## Verify the evidence

The [manifest](manifest.json) records the [base revision](https://github.com/simonsickle/llmcpu/commit/484f61f13853a4ad112cc0318195fb1ca44feac3c8ae81b9c611f03ea8e03b6d), uncompressed staged patch hash, candidate tree, build inputs and guard executable. The [raw files](raw/) preserve the original successful transcript, two active traces and two checksum lists as lossless gzip copies. An earlier launch while the shell script was being edited stopped at a shell error and produced no test result. The archived run used the completed scripts and a new output directory.

Run these checks from the repository root using Python 3.11 or later. The verifier checks both traces, repack and kernel markers, conversion counts, output coverage, hints, declines and control order. It treats recorded absolute paths as labels. Individual FP32 values are recomputed only during a live run.

~~~sh
d=results/desktop/granite-routing/four/native
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS -m unittest discover -s "$d" -p 'test_*.py'
~~~

## Repeat on Linux

Use an AVX-512 VNNI x86-64 CPU with GNU C++ 14.2, GNU ld and the [desktop build tools](../../../../../DESKTOP.md#linux-x86-64). These commands export the original tree into a temporary directory and validate source fingerprints before and after applying the patch. A fresh compiler or build directory may change static library and executable hashes. Each new binary is checked against its own receipt.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/granite-routing/four/native"
base=484f61f13853a4ad112cc0318195fb1ca44feac3c8ae81b9c611f03ea8e03b6d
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

To match the captured affinity, prefix the two guard shell commands with `taskset -c 1` on a host where CPU 1 is available.
