# MXFP4 scale lookup in one AVX-512 register

**Keep the existing kernel for this workload.** The proposed 16-entry lookup lost all 24 synthetic pairs. The median ratio of current to candidate time was 0.8399× with one bank of weights and 0.8697× with 32. [Recorded medians and paired order](summary.md) cover one CPU on the Linux benchmark host. There was no full-model trial of this candidate.

The [GGUF sampling study](../README.md) found just seven misses in 2,304 tiles for the interval 116–131. Sparse fallback made the idea plausible. The check itself still costs work on every successful tile.

## Implementation

The [new leaf](window.S) replaces the two dependent scalar exponent lookups in each 34-byte block pair. Two dword broadcasts at offsets 0 and 17 read the exponents and three payload bytes apiece, remaining inside the pair. A high-half write mask places each exponent in eight lanes. Subtraction of 116 leaves the exponent offset modulo 256 in the low byte, independent of the three higher bytes. VPERMPS indexes 16 exact half-scale FP32 values with the low four bits. An OR across the loop and a final VPTESTMD against 0xf0 detect every out-of-range exponent.

The [wrappers](wrap.cpp) interpose on only llmcpu_mxprepare512 and llmcpu_mxrows_1. They keep the original Q8_0 panel and the −128 activation check. Each preparation replaces the worker's ticket. The candidate requires AVX-512 VNNI, one input, 45 block pairs, a 24,480-byte pitch between four streams, a matching panel, finite activation scales, masked floating-point exceptions and ordinary inference mode. The original payload decoding, VNNI correction, even and odd FP32 chains and final reduction remain intact. An invalid scale returns before any output store. The wrapper restores the incoming MXCSR and replays the entire four-row tile on the original kernel.

The new sequence trades scalar table reads for a masked broadcast, vector subtraction, dependent OR and a cross-lane permutation. Candidate admission also checks the input scales and reads MXCSR. The frequency of replay alone cannot explain the observed gap under the [equal-cost approximation](../README.md). These trials do not isolate individual instructions or distinguish the costs of the wrappers and lookup.

## Native and timing checks

The [guard](probe.cpp) exercises all 256 exponent bytes in all four streams at both ends of even and odd block pairs. It covers 16 combinations of rounding mode, FTZ and DAZ, every single-outlier position, an all-255 tile, both signed zeros and guard pages at either end. It compares the original leaf and wrapped results against GGML's mapped MXFP4 row dot and requires no provisional write on a miss. The separate dispatch checks include malformed layouts, −128 activations, nonfinite multipliers, stale tickets and ordered verification. [The log](raw/build.log) records 74,616 FP32 comparisons, 528 direct hits, 8,418 forced replays, 20 declines and seven disabled settings.

For timing, the probe uses synthetic weight codes and exponents with a deterministic outlier schedule. One bank contains 2,880 raw rows of 1,530 bytes. Each trial sweeps one bank 32 times or 32 banks once. One input repeats throughout. The logical byte count does not measure DRAM traffic. Both arms call the same linked row dispatcher. The control forwards to the original assembly. Two instrumented sweeps verify actual coverage, followed by four uninstrumented warm-ups and 12 paired trials per workload. Six pairs start with each arm. Clocks surround only the repeated row dispatcher calls. Every warm-up and timed trial checks its final vector after timing, including signed-zero bits.

## Verify offline

From this directory, use Python 3.11 or later. The verifier checks pinned source and guard manifests, build and binary records, the raw timing hashes, all arm orders, injected outlier counts and derived results. The original binary and weights are unnecessary.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS verify.py
~~~

## Rebuild and repeat

Use a Linux x86-64 AVX-512 VNNI machine with GNU C++ and binutils. The CPU archive baseline is [522acd6](https://github.com/simonsickle/llmcpu/commit/522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384) and [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa). Follow the [desktop guide](../../../../DESKTOP.md) for a normal CPU Release build at build/linux. Set d to the absolute directory of this archived kernel. Run these commands from the source checkout with CPU 1 available and other workloads idle.

~~~bash
set -euo pipefail
sha256sum -c "$d/source.sha256"
mkdir -p local-runs
fresh=$(mktemp -d -p local-runs)
taskset -c 1 bash "$d/build.sh" "$fresh/native" > "$fresh/build.log" 2>&1
for mode in resident stream
do
    taskset -c 1 env -i PATH="$PATH" LLMCPU_STOCK=0 "$fresh/native/probe" "$mode" > "$fresh/$mode.jsonl"
done
python3 -BS "$d/verify.py" --fresh "$fresh"
~~~

The historical build script pins both source files and static libraries. Locally built archives may differ. To record a new library identity, first check the source pins, copy this directory to a fresh location and regenerate only static.sha256 there with the following commands. Use that copy as d for the new run. Keep the archived identities for offline verification.

~~~bash
sha256sum -c "$d/source.sha256"
copy=$(mktemp -d)
cp -R "$d/." "$copy/"
cut -c67- "$d/static.sha256" | xargs sha256sum > "$copy/static.sha256"
d=$copy
~~~
