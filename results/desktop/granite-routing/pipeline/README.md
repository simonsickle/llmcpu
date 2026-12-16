# Keep each selected Granite expert on one CPU worker

[Results](summary.md) · [Prototype patch](v3/candidate.patch) · [Native graph guard](v3/guard.cpp) · [Replay driver](measure/run.py)

The two- and four-worker [Granite row schedules](../README.md) already give each selected expert to a single worker within each projection. This experiment lets that worker complete the gate, up, SwiGLU and down operations together. It tests ordinary mapped weights and one input position. There is no second weight layout.

## Scope and arithmetic

The candidate enters GGML's CPU operator-fusion hook on a complete four-node sequence. GGML must allow the first three results to be elided. The gate and up operations may appear in either order, but the SwiGLU inputs must identify their roles unambiguously. They must share the same activation and the same eight distinct selected IDs from 32 experts. The three weights must use the CPU_Mapped buffer with 1,024 input coordinates, 512 hidden coordinates, Q4_K gate and up, and Q4_K or Q6_K down.

Each worker sorts the IDs by physical expert, quantizes the common 1,024-coordinate input once with the existing Q8_K quantizer, and owns four complete experts on two workers or two on four. It calls the existing raw Q4_K dispatcher for both first projections, GGML's 512-coordinate SwiGLU function, the existing Q8_K quantizer and the corresponding mapped down product. The scratch for zero-block group sums follows the same physical traversal and lifetime as the row schedule. The final 1,024-value row returns to its original rank. The original graph still applies router weights and sums ranks in order.

Set LLMCPU_STOCK=0, LLMCPU_GRANITE_ROWS=1 and LLMCPU_GRANITE_PIPE=1 to enable the experiment in a patched build. All three must match exactly. Ordinary verification, reference execution, other worker counts, profiling builds, additional scales or precision settings, external readers, hint hooks, aliased outputs, malformed layouts and disabled CPU features retain the ordinary graph. The prototype requires AVX-512 VNNI. The patch leaves defaults unchanged.

## Native guard

The graph test uses the GGML mapped-pointer buffer interface over deterministic synthetic weight tensors. For each down type and both first-projection graph orders, it exercises six sets of expert IDs on two and four workers. Inputs include tied signed peaks, zero activations and negative-zero spans. One expert has a forced zero block in the hidden result. One- and three-worker tests verify the unfused graph.

Each test first marks the gate as an externally observed result so GGML must materialize all four original operations. The guard checks gate, up, activation and down against the b13171 stock quantizer and direct row dots with the same GGML activation function. An observer available only in the native test checks every worker assignment, both Q8_K buffers and all four FP32 vectors per selected expert. The byte count includes a repeated check of the common input at every selected expert. The observer also requires the intermediate graph buffers to stay untouched. The weighted rows and ordered sum must match the materialized baseline. The ordinary checker is linked from a separate object with the observer removed.

The first guard draft accumulated temporary workspaces in a fixed GGML arena. The next used a thread-count accessor declared without an implementation in the pinned release. The third guard uses the returned graph plan, an independently allocated workspace with sentinels on both ends, and a constant arena-usage check. Only the completed third guard contributes measurements. The candidate patch is identical across drafts.

## Verify offline

In this directory, use Python 3.11 or newer. No CPU kernels or models run during this check.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS verify.py
python3 -BS measure/test_markers.py
~~~

The verifier checks the original patch and test sources against their build manifest, all guard logs, graph and output counts, and any archived coverage and timing reports. Native buffers and scores are compared during capture. The archive contains their checks and digests.

## Reproduce the native checks

Set d to the absolute path of this study. Use a source checkout of [522acd6](https://github.com/simonsickle/llmcpu/commit/522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384) with [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa) and an ordinary Linux CPU Release build under build/linux. Run from that checkout's root. GNU binutils, GNU C/C++, Python 3.11 or newer and AVX-512 VNNI are required. Substitute available CPU IDs if appropriate.

~~~bash
set -euo pipefail
mkdir -p local-runs
fresh=$(mktemp -d -p local-runs)
CHECK_CPUS=1,3 CHECKER=0 TMPDIR=/dev/shm taskset -c 1 bash "$d/v3/build.sh" "$fresh/native"
~~~

The quick build applies the same dispatch and CPU-loop changes in two private translation units. It checks that the emitted patch matches the archived one. The build also pins the original libraries. Locally compiled archives can differ because of compiler versions and paths. To record different local libraries, verify the source pins and regenerate only the static archive hashes in a private copy before the build.

~~~bash
sha256sum -c "$d/v3/source.sha256"
copy=$(mktemp -d)
cp -R "$d/." "$copy/"
cut -c67- "$d/v3/static.sha256" | xargs sha256sum > "$copy/v3/static.sha256"
d=$copy
~~~

## Replay the actual model

Use the pinned Granite GGUF and independent mapped checker under build/upstream/bin. The historical checker digest is pinned in the script. A different trusted local reference would need its own recorded identity. The driver seeds exact token IDs using upstream, replays them with matching CPU affinity, then requires the entire input, top-token and vocabulary score stream to match on the row and fused paths. Coverage requires one marker for block 23 per prompt chunk, then blocks 0–23 in order for each singleton, including twelve Q4_K and twelve Q6_K down matrices. The [prefix control](measure/PREFIX.md) repeats the same input with a two-output continuation that has no singleton layer. Its only fusion events must exactly match the leading block-23 events of the main run. The verifier checks both arms against their matching upstream outputs in each run. The first command links only the uninstrumented checker against the private objects.

~~~bash
taskset -c 1 bash "$d/measure/link.sh" "$fresh/native"
taskset -c 0,2 python3 -BS "$d/measure/run.py" --bin-dir "$fresh/native" \
    --prefix 8 --steps 4 --out "$fresh/pilot.json"
taskset -c 0,2 python3 -BS "$d/measure/run.py" --bin-dir "$fresh/native" \
    --prefix 15 --steps 32 --out "$fresh/proof.json"
~~~

The optional clock pass requires a matching proof, a fresh output file and the same CPU mask. It launches 12 process pairs with each order used six times. Each process first executes the full trajectory without clocks, synchronizes, clears the KV state and replays. The timer covers singleton graph processing through synchronization. It excludes model loading, prompt processing, tokenization, score readback and verification. Every timed output must match the upstream trajectory. Each branch runs the same binary with LLMCPU_GRANITE_ROWS=1. Only the pipeline switch differs. There is no clock or warm replay in the coverage pass and no layer trace in the clock pass.

~~~bash
taskset -c 0,2 python3 -BS "$d/measure/run.py" --bin-dir "$fresh/native" \
    --prefix 15 --steps 32 --proof "$fresh/proof.json" --out "$fresh/time.json"
python3 -BS "$d/measure/run.py" --audit "$fresh/time.json"
~~~
