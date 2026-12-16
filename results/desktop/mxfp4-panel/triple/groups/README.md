# Many prompt positions for one MXFP4 expert

**Test groups of 32 or more positions in a model.** The sixteen-input kernel won 136 of 144 pairs in that range. The geometric mean speed ratio was 1.1926×. All twelve case medians favored the prototype, ranging from 1.0513× to 1.2973×. At just sixteen positions the new kernel won 17 of 48 pairs with a median ratio of 0.9598×. The runtime stays unchanged during this test.

A longer prompt can send dozens of inputs to the same expert. In the [mapped expert loop](../../../../../src/desktop/experts.inc), a worker visits the same small strip of rows until it has finished every position assigned to that strip. Can the [sixteen-input prototype](../README.md) exploit that pattern when the following strip comes from a different address?

The [modified probe](multi.cpp) uses 512 consecutive distinct weight strips and 16 rotating sets of Q8_0 inputs. Each strip gets one set. Each set has 16, 32, 64 or 128 distinct positions. Within a strip, a group of sixteen uses two calls to the ordinary eight-input kernel or one call to the three-row prototype. A new group reads different activations and revisits the same weights. Only the inputs repeat after sixteen strips. The previous [streaming test](../summary.md) used distinct positions at every strip. Both tests use synthetic MXFP4 weights with the GPT-OSS width of 2,880.

[Raw intervals](pairs.tsv) · [Results by shape](summary.md) · [Probe inputs](inputs.sha256) · [Build and guard checks](build.log)

## Method

* The [build script](build.sh) replaces only the timing function in the [previous probe](../probe.cpp). It reuses the two original kernels, the guard checks, the static GGML libraries and the desktop source identified by the [same build](../../../batching/prefix-blocks/interleaved/README.md).
* Each interval visits 512 strips of 64 or 128 rows. The logical weight volume is 50,135,040 or 100,270,080 bytes per interval before reuse. The permuted activation rows have a pitch of 3,060 or 12,240 bytes. The largest case reserves less than 187 MiB for input, output, reference, routing, weights and scratch combined.
* The test ran on logical CPU 1 of a Linux AMD EPYC 9V74 VM with AVX-512 VNNI. Both kernels warmed up once. Twelve pairs per case split evenly by run order. Times include activation preparation, dot products, weight preparation where applicable and output stores. The driver compares every output and its surrounding padding to the GGML reference after every interval, outside the clock.
* The [decision rule](summarize.py) covers the twelve cases with at least 32 positions. To justify a model trial, the geometric mean of all 144 paired speed ratios must exceed 1.06, both order medians must exceed 1.03, the new kernel must win at least 96 pairs and every case median must reach 0.97. The 16-position control is reported separately. The [tests](test_summary.py) include the win-count boundary and corrupted reports.

These measurements exclude expert selection, scheduling across cores, page faults on a model file and all other model work. The observed distribution of routed positions in a real model can differ from this sweep.

## Verify offline

From the repository root, use Python 3.11 or later. Keep the [original study](../README.md) in place.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple/groups
(cd "$d" && sha256sum --quiet -c SHA256SUMS inputs.sha256)
python3 -BS "$d/test_summary.py"
python3 -BS "$d/summarize.py" "$d/time" --native "$d/native" | cmp - "$d/summary.md"
python3 -BS "$d/summarize.py" "$d/time" --native "$d/native" --tsv | cmp - "$d/pairs.tsv"
~~~

## Repeat the sweep

Use the [original build instructions](../README.md#repeat-on-linux) through the Ninja step to produce the desktop source tree and static libraries at `$s`. From the repository root, on an otherwise idle AVX-512 VNNI CPU, run the following commands. The check does not require a model. Use a new directory for each build and keep `native.src` next to `native` until the sweep finishes.

~~~bash
set -euo pipefail
d=results/desktop/mxfp4-panel/triple/groups
w=$(mktemp -d)
taskset -c 1 bash "$d/build.sh" "$w/native" "$s"
taskset -c 1 bash "$d/sweep.sh" "$w/native" "$w/time"
~~~
