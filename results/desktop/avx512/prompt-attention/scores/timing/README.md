# Score scaling on fully visible attention tiles

[Results](summary.md) · [Clock readings](native.tsv) · [Trace](trace.log) · [Build record](record.json) · [Operator study](../README.md)

The [benchmark](bench.cpp) times the AVX-512 score step between key packing and row maxima on one Linux logical CPU. A uses the existing sequence in the patched b13171 operator. It clears the full 64 × 64 panel, computes the 128-term dot products with the wide kernel, scales the valid scores with `ggml_vec_scale_f32` and adds the visible mask with `ggml_vec_add_f32`. B uses `fa512::scores` to start each accumulator at positive zero, finish scaling and addition in registers, then check for finite output. A rejected candidate fails the run.

Both paths use the same synthetic FP32 queries and eight packed FP32 key panels in rotation. The keys are exactly representable in FP16. The scale is the FP32 approximation to 1/√128. The two cases cover a full tile and a partial tile of 22 queries. A partial tile still clears all 64 rows in A. The timing excludes key conversion, mask classification, reductions, weighted values and the rest of the model.

## Clocks and checks

Each shape has one calibration pair of 1,024 tiles per arm and eight measured pairs. Calibration sets one tile count per shape targeting 175 ms per arm. The count is bounded between 256 and 131,072 and rounded down to a multiple of eight. The full tiles follow AB, BA, BA, AB twice, and the partial tiles follow the opposite order. The shapes exchange their starting position every two rounds.

Each arm warms up for 256 calls, checks every valid FP32 score against the reference and resets its output buffers before starting the raw monotonic clock. The two arms use the same indirect call boundary. A compiler barrier preserves the stores after every call. Each measured interval ends before another bitwise comparison of the final eight panels and their checksum. Calibration, warm-ups, validation and console output are excluded from the results. The [verifier](run.py) checks CPU selection, dispatch traces, order, calibration, interval boundaries, stable checksums and all derived statistics.

## Verify offline

From the repository root with Python 3.11 or newer, run the following. The original recording used logical CPU 2. No model or native executable is required.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/scores/timing
python3 -BS "$d/run.py" --out "$d" --original
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Use the [candidate export](../README.md) as `s` and its unmodified control build, containing the three original GGML libraries under `build/linux`, as `old`. The benchmark needs GCC, the pinned b13171 sources under `.deps`, and a CPU with AVX-512 VNNI. Select an available logical CPU and an executable scratch directory. Fresh builds can have different library digests. The original archive requires its own digests through `--original`.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/scores/timing
cpu=2
work=$(mktemp -d)
taskset -c "$cpu" python3 -BS "$d/run.py" --source "$s" --build "$old/build/linux" --out "$work/timing"
python3 -BS "$d/run.py" --out "$work/timing"
~~~
