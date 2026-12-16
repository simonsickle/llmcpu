# Cost of exact maxima before the attention softmax

The [benchmark](bench.cpp) times one step of the tiled attention loop. Each query row contains 64 FP32 scores with any mask already added. Path A calls `ggml_vec_max_f32` from the [pinned CPU header](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/vec.h#L1733-L1743). Path B tries the AVX-512 function on the same tile and calls the same GGML function on every rejected row. Both paths write one output per row.

The Linux operator uses AVX2 compiler options. The original maximum compares the accumulated value to each successive score. A tie or unordered comparison returns the newer score. For example, a NaN between a large value and a smaller one can change which value survives. A tie between positive and negative zero can change the sign bit. Path B declines rows containing either zero, any NaN or a subnormal. It can compare ordinary nonzero scores and infinities as signed integers after reversing the low 31 bits of negative encodings.

## Inputs

Synthetic scores come from a repeatable sequence of odd integers divided by 8,192. They lie strictly between −8 and 8. The last two cases deliberately introduce exceptional values.

| Case | Rows | Tiles in rotation | Construction |
| --- | ---: | ---: | --- |
| hot | 64 | 1 | Reuse one score tile |
| dense | 64 | 8 | Rotate through eight tiles |
| diagonal | 64 | 8 | Set scores after each row’s diagonal to negative infinity |
| tail | 11 | 8 | Stop partway through the query tile |
| mixed | 64 | 8 | Force the original reduction on every fourth row |
| stress | 64 | 8 | Force the original reduction on every row |

The untimed check tries every valid prefix of each tile with varying alignment. It compares FP32 bits, input bytes, output boundaries, fast row masks and the floating-point control and status register with all four combinations of flush-to-zero and denormals-are-zero. The exceptional fixtures include both signed zero orders, positive and negative subnormals, and quiet and signaling NaNs at different positions.

Each case has two warm-up pairs and 16 measured pairs. Cases rotate between rounds. Each case follows AB, BA, BA, AB or its inverse, repeated four times. Each arm uses a monotonic raw clock for 4,096 iterations with no terminal output inside the interval. Compiler barriers keep all tile stores observable. The [driver](run.py) preserves the exact compiler command and input hashes, checks every observation and summarizes both orders separately. The step timings exclude mask addition, softmax, model inference and launch overhead.

## Repeat

Start with the patched Linux source export at `$s`. The build needs the pinned llama.cpp files under `.deps` and a CMake Ninja configuration with `CMAKE_EXPORT_COMPILE_COMMANDS=ON` under `build/linux`. Use a quiet Linux x86-64 machine with AVX-512F and DQ, the desktop AVX2 prerequisites and Python 3.11 or newer. Choose an available logical CPU for `cpu` and an executable temporary filesystem. From this directory run the following commands.

```bash
set -euo pipefail
cpu=1
work=$(mktemp -d)
taskset -c "$cpu" python3 -BS run.py --source "$s" --out "$work/timing"
python3 -BS run.py --out "$work/timing"
(cd "$work/timing" && sha256sum -c SHA256SUMS)
```

The executable `bench` can stay in the private build folder. To verify an archived run, supply `--out` pointing to the directory with `record.json`, `native.tsv`, `summary.md` and `SHA256SUMS`. That check uses only Python and the two benchmark source files.
