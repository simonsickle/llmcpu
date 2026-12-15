# AVX-512 attention on mapped Qwen3 weights

At a 3,584-token prefix, Qwen3 0.6B Q8_0 decoded a token in **45.47 ms** with grouped AVX-512 attention and **51.26 ms** with the default CPU path. The candidate won seven of eight pairs. The median within-pair ratio was **1.156×**. This experiment measured single-token graph execution on three CPU workers with a warm model. It provides no GPU comparison.

[Full measurements](summary.md) · [Every paired ratio](summary.json) · [Original reports and commands](manifest.json) · [Source and build identities](sources.json)

## What the experiment changes

The [candidate kernels](native/kvwide.cpp) handle two query heads at a time. They convert 128-channel FP16 keys to FP32 for two dot products, preserving the existing reduction order. The value kernel keeps both 128-channel accumulators in sixteen 512-bit registers, converting each value row once for the two heads. When an attention maximum changes, the rescaling multiplication rounds before the next fused multiply-add. The runtime's mask handling, online softmax, key partitioning and final reduction remain in place.

| Baseline | Comparison | What it measures |
| --- | --- | --- |
| Existing grouped F16C | [One process](probe/README.md) alternates original and candidate kernels | Effect of switching the two inner loops |
| Default, grouping disabled | [Two resident processes](probe/direct/README.md) alternate on the same three CPUs | Combined effect of grouping and wider kernels |

Only the experimental binaries link the two wrappers. `LLMCPU_KV512` controls this experiment. The paired driver selects the old or wide path between graphs. The grouping switch is read once per process, so the direct study uses separate persistent processes. Their native monotonic graph intervals must stay inside successive non-overlapping controller intervals. The parked process used zero scheduler ticks across all measured Qwen3 0.6B arms.

## Reading the results

The strongest Qwen3 0.6B result was at the longest tested prefix. At 3,584 tokens, changing just the grouped kernels won all eight pairs with a median ratio of 1.226×. The direct gain over default was smaller. Both launch-order splits favored the candidate. At 2,048 tokens the direct ratio was 1.120×, with individual pairs ranging from 0.785× to 1.671×. At 517 tokens the median gain of 4.6% was smaller than the median absolute deviation of the paired ratios. These observations favor further long-context testing. They do not establish a speedup for short conversations or a default policy for other processors.

The probes replay deterministic prefixes cut from the repository's [fictional staff data](../document-alignment/staff.csv). Each pair contains sixteen greedy, one-token graphs per arm. Input tokenization, model loading, prefill, KV rollback, score checking, sampling and server transport are outside the clock. Timings use first-arm order A, B, B, A, B, A, A, B. Every pair is retained. Repeated trials share one history per length. The medians describe the tested host and input.

## Numerical and dispatch checks

The [native guard](native/guard.cpp) checks all row counts from one through 48 with five input patterns, unaligned key strides, guarded array boundaries, rescaling, signed zero and extreme finite half values. It compared 73,200 FP32 values over 5,880 selected rows. It also checked 3,410 fallback values with 49 rows or 256 channels. [Ten disabled controls](receipts/guard/session.log) rejected the wide mode. The archived [object disassembly](receipts/guard/dump.log.gz) contains sixteen packed half-to-FP32 conversions into ZMM registers.

The local score proof covers one final prompt vector and sixteen singleton vectors per length. At three lengths this is 7,748,736 FP32 values per path. The separate unmodified b13171 checker replays the sixteen continuation vectors at each length, totaling 7,292,928 FP32 values. The controllers compare the FP32 arrays byte for byte in memory before accepting reports. The stored records retain the selected IDs, per-row digests, dispatch counts and checks on the independently replayed stream. They omit the raw float arrays.

For Qwen3 0.6B the two-head path must traverse 224 key rows and 224 value rows per visible position across the 28 layers. Every measured run repeats counted warm-up and final audits. Timed calls have counters and logging disabled. All measured graph outputs must agree with the matched proof.

## Verify without models

From this directory in the repository, use Python 3.11 or newer.

~~~bash
python3 -BS archive.py --complete --require qwen3-0.6b
python3 -BS probe/test_kv.py
python3 -BS probe/direct/test_control.py
python3 -BS test_archive.py
sha256sum -c SHA256SUMS
~~~

The [archive checker](archive.py) verifies the [guard launcher](native/check.sh), native source pins, guard outputs, link receipts, compressed and uncompressed report hashes, original console logs and regenerated tables. `--complete` requires all four reports for each present model. Omit it for a partial addition. `--extract PATH` restores the exact original JSON and logs into a new directory. Use `--add` followed by named JSON paths to append captures from the original build with their same-stem logs. Each new timing requires its exact score proof. Re-importing the same bytes is safe. Changed replacements are refused.

## Rebuild and replay on Linux

Use a Linux x86-64 machine with AVX-512 VNNI, CPUs 0, 2 and 4 available, OpenSSL development headers, GCC, GNU-compatible linker wrapping and the [desktop prerequisites](../../../DESKTOP.md). The [measured static libraries](probe/static.sha256) use the source from commit `522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384`. The public drivers retain the original executable, library and source pins. [fresh.py](fresh.py) checks the source file digests, then records the new static library hashes and independent checker's identity in a separate local copy. The kernel and native harness sources stay unchanged.

Start in a checkout containing this report. The commands use a new export and run the archived model and length combinations.

~~~bash
set -euo pipefail
study="$PWD/results/desktop/kv-wide"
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
models=(qwen3-0.6b)
if test -f "$study/raw/kvbench65-check-qwen3-4b.json.gz"; then models+=(qwen3-4b); fi
python3 scripts/fetch_desktop.py "${models[@]}"
fresh="$work/study"
out="$work/replays"
mkdir "$out"
python3 -BS "$study/fresh.py" "$fresh"
bash "$fresh/native/check.sh" "$work/guard"
bash "$fresh/probe/build.sh" "$work/paired" "$fresh/native/kvwide.cpp"
bash "$fresh/probe/direct/build.sh" "$work/direct" "$fresh/native/kvwide.cpp"
python3 -BS "$study/archive.py" --commands > "$work/replay.sh"
source "$work/replay.sh"
python3 -BS "$study/fresh.py" "$fresh" --compare "$out"
~~~

The last command audits the locally pinned reports and compares their input IDs, default score and token history and independent replay stream digests with the archived controls. New timings can vary.
