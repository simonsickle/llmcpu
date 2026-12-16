# Softmax with dense and triangular tiles

[Measured pairs](summary.md) · [Timings](time.csv) · [Kernel and accuracy](../README.md) · [Probe source](../probe.cpp)

The [same binary](../build.json) contains the linked b13171 CPU implementation and the proposed 64-column AVX-512 implementation. This microbenchmark isolates the row operation, including the in-place writes and returned denominator. Matrix products, the maximum search, tokenization and the rest of model execution are outside the clock.

Each call starts with 64 FP32 inputs between −8 and 0 and a known maximum of 0. Every row has a visible zero. A triangular tile of 64 rows masks columns after the diagonal with negative infinity. This leaves one fully visible row and 63 rows that use the original function in both paths. The four workloads contain no triangular tiles, all triangular tiles, one triangular tile in eight or one in 64. The other tiles are fully visible.

Each timed interval contains 4,096 rows. The driver restores the input before starting each clock. Then it compares the output buffers and FP64 sums after running both paths. A mismatch interrupts the run. A round sums 16 such intervals per path. One round of each workload warms the code and data before the eight recorded rounds. The first path follows ABBA twice, with A for the reference and B for the candidate. This is a synthetic, single-worker test. A full model's mix of row types depends on the prompt, cache and mask.

## Verify offline

From the checkout root with Python 3.11 or newer, use the parent verification for the actual executable and source, then regenerate the table and validate the interval counts, order and digests.

```bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/reductions/softmax/timing
python3 -BS "$d/../../verify.py" softmax
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
```

## Repeat locally

Start with a successful [direct probe](../README.md#verify) and set `direct` to its output directory. Pin to an available CPU on an idle AVX-512 VNNI Linux host. The timing run omits tracing. The CSV records aggregate nanoseconds per path in each round.

```bash
set -euo pipefail
test ! -e "$direct/time.csv"
taskset -c 1 env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_FA512=1 LLMCPU_FA512_SOFTMAX=1 \
    "$direct/softmax" --time >"$direct/time.csv"
python3 -BS - "$d" "$direct/time.csv" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
import collect
print(collect.render(Path(sys.argv[2]).read_bytes(),{})["summary.md"].decode())
PY
```

The [collector](collect.py) checks the archived run against the original direct probe with `--compare DIR`. It expects the original executable, original logs and original CSV bytes. A new run produces its own timing values.
