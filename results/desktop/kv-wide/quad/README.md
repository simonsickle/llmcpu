# Four Qwen3 queries per FP16 cache row

[Checked results](summary.md) · [Build and capture identities](manifest.json) · [Kernels](kernel.inc) · [Guard cases](guard.inc)

Qwen3 4B Instruct 2507 has 32 query heads and eight key/value heads per layer. In a single-token decode four adjacent queries use the same keys and values. The [earlier two-head experiment](../README.md) reads each cache row twice to handle the four queries. This Linux experiment shares each conversion across all four heads. It requires a separate probe build.

## Computation

The key kernel maintains eight ZMM accumulators, two per head. Each holds two independent eight-lane partial dot products. It converts each group of 32 FP16 key coordinates to FP32 once and multiplies by four query vectors. The addition tree matches the pinned b13171 reference.

The value kernel visits 64 distinct coordinates at a time. Four heads times four registers per head leaves 16 active accumulators. Both halves replay the same compact list of time steps in ascending order, with disjoint value loads. When a new attention maximum arrives, the prior value is multiplied by its scale before the next fused multiply-add. A private 48-byte step record carries four sets of coefficients. The previous 40-byte record is unchanged.

The [adapter](bridge.cpp) intercepts GGML's external flash-attention entry point. All three modes use one split per worker and the exact final reducer extracted from b13171. The [generator](generate.py) requires the upstream and desktop reducer sources to match. The prefill uses the existing implementation on full 256-token chunks. During each of the following 16 single-token steps the driver explicitly selects one mode on the same model, context, CPU pool and cache state. A rejected call invalidates the trial.

| Mode | Attention computation |
| --- | --- |
| Plain | Original single-head `llmcpu_kv_chunk` fallback with grouping off |
| Pair | Original grouped code with the [previous AVX-512 wrappers](../native/kvwide.cpp) |
| Quad | Four-head AVX-512 scores, 48-row mask walk, online softmax and two 64-channel value passes |

The name of the existing grouped trace still mentions F16C. Separate counters verify that each paired inner loop executed AVX-512 and that neither F16C inner loop processed any rows. The quad route accepts only one FP32 query at a time, 128 channels, FP16 keys and values, a positive-zero and negative-infinity mask, three workers, and more than 2,048 through 4,096 cache columns. Key 2,049 must be visible. Bias, sinks, sparse indices, score caps and reference mode are excluded.

## What is checked

The same executable runs the native guard and model replay. The guard compares each worker's maximum, softmax denominator and 128 unnormalized value coordinates per head against the original GGML computation. It also compares the counted and uncounted variants, padding and sentinel values. The inputs use two irregular strides, masked holes with NaN data, fully masked ranges, ties, changing maxima, signed zero, partial blocks and all short runs through 49 rows. Invalid tensor and dispatch cases must decline. No model is needed for these checks.

The integrated test uses Qwen3 4B Q4_K_M on CPUs 0, 2 and 4 with strict placement, polling disabled and zero GPU layers. A warm-up and a reverse-order verification surround each measured set. For each mode and each step the instrumented pass must identify all 108 worker chunks across 36 layers. At context length L, each four-head inner loop must process 288 × L rows. The pair route must process 576 × L. Full-vocabulary score comparisons are bytewise and outside the clocks. Every local execution must reproduce the 16-step greedy continuation. The final prompt score vector is shared. All 16 subsequent vectors are also checked against a fresh b13171 replay or linked to matching vectors in a previously verified b13171 comparison.

The three modes rotate through 12 trials per prefix, with every permutation appearing twice and each arm first four times. Timings cover the single-token graph call through synchronization. One trial contains 16 steps with an identical sequence of IDs, followed by removal of those 16 cache positions. Model loading, prompt work, cache rewind, sampling, output delivery, counter access, logging and score verification lie outside these clocks. In the raw format `pair` identifies a three-mode trial. The [summary](summary.md) reports the median of within-trial ratios. The paired and four-head alternatives share the same plain reference. Their speed ratios cannot be added.

## Check the original evidence

From the repository root, with Python 3.11 or later, these commands require no model or native build.

~~~bash
d=results/desktop/kv-wide/quad
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_compare.py"
python3 -BS "$d/test_archive.py"
python3 -BS "$d/archive.py"
~~~

The manifest stores the guard transcripts, controller hash, input materials, executable digest and exact identities of the raw reports and their uncompressed bytes. The unmodified controller accepts the original build only. During capture, `compare.py check` uses the independent upstream executable by default. Supplying `--primary FILE` uses a matching 4B check from the [earlier controller](../probe/run.py) and requires the exact same file with later timing and audit commands. Timing also needs the corresponding four-head `--proof FILE`. Reports use exclusive creation.

## Rebuild on another Linux host

Use the [desktop prerequisites](../../../../DESKTOP.md#linux-x86-64), GCC, OpenSSL development headers, AVX-512 VNNI and access to CPUs 0, 2 and 4. The commands start in the checkout containing this report. The [local helper](fresh.py) uses an independent export and records the new static libraries, paired wrapper, generated file paths, executable and upstream checker. The original reducer, model, kernel and replay logic must match. Build and verify the native files first.

~~~bash
set -euo pipefail
study="$PWD/results/desktop/kv-wide"
driver="$study/quad"
base=522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384
work=$(mktemp -d)
git archive "$base" src tests scripts | tar -x -C "$work"
mkdir -p "$work/results/desktop/document-alignment"
cp "$study/../document-alignment/staff.csv" "$work/results/desktop/document-alignment/"
cd "$work"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
test "$(git -C .deps/llama.cpp rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target llama-server --parallel 3
cmake -S src/desktop -B build/upstream -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build build/upstream --target check-desktop-logits --parallel 3
bash "$study/native/check.sh" build/kvwide65
python3 -BS "$driver/fresh.py" prepare
d=results/desktop/kv-wide/quad
bash "$d/build.sh" build/kvquad73
python3 -BS "$driver/fresh.py" pin
~~~

For a model comparison in the same export, use the two lengths by default or pass `--prefix 3584` to the check for just the longer context. The final command compares hash and token histories with archived measurements of the same lengths when available.

~~~bash
python3 scripts/fetch_desktop.py qwen3-4b
run=(taskset -c 0,2,4 python3 -BuS "$d/compare.py")
"${run[@]}" check --work build/kvquad73 --out check.json
"${run[@]}" time --work build/kvquad73 --proof check.json --out time.json
python3 -BS "$driver/fresh.py" compare --check check.json --time time.json
~~~
