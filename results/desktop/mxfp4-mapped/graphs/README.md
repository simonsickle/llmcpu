# Checking mapped arithmetic on packed MXFP4 experts

The [experimental patch](candidate.patch) keeps the eight-row CPU_REPACK storage and changes how the CPU accumulates expert products. In **20 synthetic GGML graphs, all 2,004,480 FP32 results matched the original mapped x86 row dot bit for bit**. Ordinary packed arithmetic differed at 1,694,106 positions on the same inputs. These graphs test arithmetic, assignment and dispatch. The [model study](../README.md) measures the rest of the model.

## What was compared

The [graph fixture](graph.cpp) uses 32 experts, 2,880 input and output channels and four selected experts per token. A gate or up projection shares one input across experts. A down projection uses four. Each run packs deterministic raw weights with the pinned b13171 backend, calls GGML MUL_MAT_ID and independently evaluates all selected rows from the original 17-byte blocks. It also evaluates the original packed GEMV on the same activation bytes. The candidates and controls use distinct expected results.

| Execution | Graphs | FP32 results | Reference | Mismatches |
|---|---:|---:|---|---:|
| Enabled AVX-512 VNNI | 20 | 2,004,480 | Mapped x86 dot | 0 |
| Unset | 8 | 276,480 | Ordinary packed GEMV | 0 |
| AVX-512 disabled by software | 8 | 276,480 | Ordinary packed GEMV | 0 |
| Stock kernels | 8 | 276,480 | Ordinary packed GEMV | 0 |

On one worker the active run checks one and five inputs. On three workers it checks 1, 2, 3, 4, 5, 16, 17 and 33. Every width runs with both input layouts. The two largest widths include 16 missing selections marked with ID −1. GGML must zero those outputs. The remaining negative controls check one and five inputs on both worker counts and both layouts.

The independent [guard-page test](check.cpp) checks **309,760 FP32 results** across 1–16 columns, all 256 exponent encodings, four flush-to-zero and denormals-are-zero settings, odd tile counts and unaligned weights. An activation containing −128 or a nonfinite half scale invokes the mapped fallback. The first fallback marker in the [captured output](graph.log) belongs to that deliberate test. None occurred in the active synthetic graph run.

## How the kernel works

Each block stores eight exponents followed by two groups of eight payload bytes per row. The kernel uses a nibble lookup biased by 12. VNNI combines each four-product integer dot with the corresponding activation correction. Each column maintains separate even and odd block accumulators. The final sum joins the two chains and combines lanes at offsets four, two and one in the same order as the b13171 mapped AVX2 dot. The fallback reconstructs one raw row at a time for that same dot.

A single activation feeds two disjoint streams of packed weights. An odd final tile uses one stream. During prompt evaluation two or three activations can share each weight load and code lookup. A strip serving more than three activations covers at most 128 output rows. Each worker reuses its existing 144 KiB scratch panel. At this model width the 16 separate activation panels together occupy 138,240 bytes.

The patch targets the pinned GPT-OSS shapes and CPU build on Linux x86-64. It requires `LLMCPU_MX_MAPPED=1`, `LLMCPU_STOCK=0`, a supported AVX-512 VNNI host and the x8 layout. It leaves the normal launcher defaults intact and declines disk document checkpoints when enabled. External projection scales on other models are outside this experiment. Repacking the full model can take time at startup. These synthetic checks make no speed claim.

## Verify the saved evidence

The [manifest](build.json) records the exact CMake inputs changed by the patch, original source revision, resulting tree, compiler and model-probe executable hashes. The graph output is the contiguous graph-test excerpt from the build transcript. The archived patch represents two empty context lines with blank lines so it can be checked into Git without trailing whitespace. The [offline auditor](audit.py) reconstructs and verifies the original Git patch hash, checks graph order and classifies all three negative controls. It cannot reconstruct individual FP32 arrays from a transcript. Run the fixtures to repeat those comparisons.

From this directory with Python 3.11 or later, run

~~~bash
python3 -BS audit.py
python3 -BS test_audit.py
~~~

## Rebuild and run without model files

Use a separate source copy at llmcpu `800ef18`, titled “Enable ordered Qwen2.5 1.5B CPU queues and validate both weight layouts against single requests”. Put llama.cpp b13171 at `.deps/llama.cpp` in that copy. The recorded system used GNU 14.2, CMake, Ninja and an AMD EPYC 9V74 Linux VM. Edit the CPU mask in both the script and graph fixture if CPUs 0, 2 and 4 are unavailable. Changes to the fixture require a separate manual test since the archive verifies the source hashes.

Start in this evidence directory with `SRC` set to the isolated llmcpu source root. The script expects a fresh output directory argument.

~~~bash
set -eu
G=$PWD
cd "$SRC"
python3 -BS "$G/audit.py" --base "$PWD"
git apply --check "$G/candidate.patch"
git apply "$G/candidate.patch"
python3 -BS "$G/audit.py" --candidate "$PWD"
B=build/mxfp4-mapped
cmake -S src/desktop -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$B" --target llama-server check-desktop-logits check-kquants --parallel 3
bash "$G/run.sh" "$B" "$B/graph-results"
~~~

The [runner](run.sh) links the guard and graph tests directly to the candidate static archives. The integrated launch uses the assembly selected by the production dispatch. Binary hashes can change across build paths and toolchains. The printed `AVX-VNNI` group name is shared with 256-bit kernels. The separate x8 markers verify which AVX-512 path actually ran.
