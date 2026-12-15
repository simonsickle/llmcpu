# Q4_0 prompt groups with 12–15 remaining inputs

[Results and coverage](summary.md) · [Native checks](native/) · [Patch](candidate.diff) · [Original split study](../README.md)

This Linux x86-64 experiment tests a way to use the AVX-512 VNNI kernels when the final 16-token group is up to four tokens short. The measured model is Qwen2.5 1.5B Instruct Q4_0 with mapped weights on an AMD EPYC 9V74 VM. The experiment is a separate patch to CPU revision `567c6bc`. The padding switch defaults to off.

Both 15- and 31-token preliminary runs reproduced the production model's 151,936 final-position scores byte for byte. Both selected token ID 311. The two-pair runs verify the mechanism. Only the eight-pair series in the [results](summary.md) contribute performance comparisons.

## What the patch changes

A worker duplicates the last valid activation in the unused positions of its 144 KiB scratch panel. It writes only the real outputs. The graph processes the original tokens and uses the usual Q8_0 activation quantization. The [source identities](sources.json) cover four runtime files and one native test. The full-group entry point keeps its 16-column minimum.

| `LLMCPU_Q40_TAIL` | Ordinary Q4_0 projections up to 128 blocks | 8,960-to-1,536 down projection, 280 blocks |
| --- | --- | --- |
| Absent, 0 or malformed | Unchanged | Unchanged |
| 1 | Permit padding | Unchanged |
| 2 | Unchanged | Permit padding |
| 3 | Permit padding | Permit padding |

- Ordinary projections use the existing valid-column count of the shared 16-column kernel. The down projection reuses its split kernel and preserves eight accumulation chains between slices. One Q4_0 block represents 32 weights.
- A final group of 12–15 inputs fits in one padded panel on the down projection. A group of 28–31 fits in two groups of 16 with only the last group padded. When a larger panel would exceed the existing capacity, the worker processes complete groups and retries the shorter tail.
- A −128 quantized activation can change the result of signed-byte negation. The helper then declines the panel and leaves every output untouched. The existing rows path remains available. The split variant keeps partial sums in private scratch until the last input slice passes its checks.
- Disabling the raw Q4_0 implementation, groups, offsets, pairs, SGEMM or VNNI prevents padding. `LLMCPU_Q40_LARGE=0` disables padding on the down projection. The study uses mapped Q4_0 matrices, three CPU workers and no GPU layers.

## Native checks

The [direct tests](native/direct3.log) compare valid lanes with the linked GGML row dot under four MXCSR rounding modes. They check reverse output ordering, null descriptors, strides, capacity, signed zeros, a sentinel in the first or last valid input, and padded matrix products. The [guard-page tests](guard.cpp) place inaccessible pages immediately after the descriptor array, weights, activations and output. On valid inputs they check scores and untouched gaps. On rejection they check the full output buffer remains unchanged.

| Mode | Direct scores | Guarded scores | Accepted guarded calls | Declined guarded calls |
| --- | ---: | ---: | ---: | ---: |
| [Disabled](native/direct0.log) | 0 | 0 | 0 | 2 |
| [Ordinary](native/direct1.log) | 232,920 | 267,144 | 192 | 333 |
| [Down](native/direct2.log) | 84,248 | 177,944 | 128 | 285 |
| [Both](native/direct3.log) | 317,168 | 445,088 | 320 | 429 |

The counts repeat shapes and rounding directions. Each row is one run. The [guard script](guard.sh) also runs eight disabled controls, four malformed masks and two cases with the down kernel disabled. The [full log](native/guard.log) records all 18 checks.

The [initial driver](native/q40-build.log) stopped after mode 0. Its shell assertion expected an active score count on a disabled control. The recorded executable printed the correct disabled marker. The [continuation](native/q40-extra.log) checked that marker and mode 3's count, then used the same executable for modes 1 and 2. The test inputs and candidate code stayed fixed.

## Interpreting the clock and dispatch counters

Each prompt length gets one process. Both arms use the same linked candidate, weights, context, strict thread pool on CPUs 0, 2 and 4 and polling level 50. A suppresses just the new gate. B permits the requested mask. Both retain the existing split policy. The [link wrappers](panels.inc) check worker placement, matrix layout, activation addresses, output ranges, gate calls and panel widths. These checks run inside the timed interval and add extra work to padded calls. A fresh uninstrumented binary could behave differently.

The model processes the last N IDs of the same 128-token basis. The logical batch and microbatch each equal N with a physical context padded to 256 positions. Every call starts with an empty logical KV cache. The first A warm-up establishes a finite FP32 reference for the final prompt position. The B warm-up and each timed call compare all 151,936 values with that reference. Earlier positions have no requested logits. Input, winner and score hashes at 15, 16, 31 and 32 tokens are also checked against the [independent production runs](../boundary/raw/). Each mode must agree at all common lengths.

Elapsed and process CPU clocks cover prompt evaluation and synchronization. Setup, tokenization, batch preparation, KV resets, output checks, sampling and generation are outside those clocks. Process CPU includes worker polling. The eight-pair schedule alternates ABBA and BAAB blocks twice. Each paired speedup divides A time by B time. The four-call comparison divides total A time by total B time in each block. The unchanged lengths 11, 16, 27 and 32 check variation. The modes run separately, so gains from different modes cannot simply be added.

The [offline auditor](archive.py) derives the following counts from the model dimensions.

- The 28 attention layers each have two ordinary projections of 1,536 rows and two of 256. The first 27 feed-forward layers add two ordinary projections of 8,960 rows each. The final layer works on just the selected token after attention. This gives 166 ordinary matrices, 498 worker visits and 4,728 eligible slabs.
- Each of the 27 down projections assigns 512 rows to each worker. That gives 81 worker visits. Each has eight slabs of 60 and one of 32. Padding each down projection thus requires 729 accepted panel calls.
- At 63 tokens the ordinary kernel needs four groups of 16. The 128-row slabs exceed the scratch limit at 48 blocks. The smaller slabs still fit. The ordinary mode records 4,398 capacity declines before shorter panels succeed. The down kernel can hold at most two groups. It retries 729 times at 47 and 63 tokens. The combined mode therefore expects 5,127 declines at 63 tokens.

## Check the archive offline

From the repository root with Python 3.11 or later, run the following. The [manifest](inputs.json) pins the upstream revision, staged tree, source patch identity, [linked archives](native/link.json), native receipts and dependencies. The checks regenerate the profiler source and transcript, reconstruct the native coverage and recompute timing summaries. They cannot recover the original FP32 arrays or independently observe a CPU instruction from an archived hash.

~~~bash
d=results/desktop/q40-split/partial
python3 -BS "$d/archive.py"
python3 -BS "$d/test_archive.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Add `--complete` to require all four series. The incremental importer accepts the original measured build only. For example, `python3 -BS "$d/archive.py" --add "$out" --series 1 2 3 --complete` adds the three original timing sets after smoke. It verifies the existing archive first, requires adjacent console logs and refuses changed replacements.

## Reproduce

Use a Linux x86-64 machine with AVX-512 VNNI, GCC 14, OpenSSL development files, GNU linker wrapping, GNU patch and the [desktop build prerequisites](../../../../DESKTOP.md#linux-x86-64). The recorded build used GCC 14.2, llama.cpp b13171 and release flags. Keep the work directory under the present repository so the launcher can find the current model resolver and published profiler helpers. The [display patch](candidate.diff) omits the single space prefix on four blank context lines. The first command restores those spaces and verifies the SHA-256 of the exact measured patch before it is applied.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/q40-split/partial"
mkdir -p build
work=$(mktemp -d "$PWD/build/q40-partial.XXXXXX")
src="$work/source"
tools="$work/driver"
out="$work/outputs"
python3 -BS "$d/proof.py" --prepare "$tools"
mkdir "$src" "$out"
git archive 567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a \
    scripts src/desktop tests | tar -x -C "$src"
python3 -BS "$d/proof.py" --before "$src"
patch -d "$src" -p1 < "$tools/candidate.patch"
python3 -BS "$d/proof.py" --after "$src"
(cd "$src" && bash scripts/build_desktop.sh)
b="$src/build/linux"
for m in 0 1 2 3
do
    taskset -c 2 env -i PATH="$PATH" LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_Q40_TAIL="$m" \
        "$b/bin/check-kquants" --q40-prompt256
done
taskset -c 2 bash "$tools/guard.sh" "$src" "$b" "$work/check-pages"
python3 -BS "$tools/test_profile.py"
python3 scripts/fetch_desktop.py qwen2.5-1.5b-q4-0
python3 -BS "$tools/profile.py" build --source "$src" --desktop "$b" --work "$work/profile"
~~~

Run one mode at a time, keeping the same shell. Use new output directories for every series. A separate rebuild can have different binary and archive hashes. The standalone `check` command verifies that series against its own build.

~~~bash
s="$out/tails54-smoke"
taskset -c 0,2,4 python3 -BuS "$tools/profile.py" run --work "$work/profile" \
    --mode 3 --pairs 2 --lengths 15 31 --reference "$d/../boundary/raw" \
    --output "$s" > "$s.log" 2>&1
python3 -BS "$tools/profile.py" check --mode 3 --pairs 2 --lengths 15 31 \
    --reference "$d/../boundary/raw" --output "$s"
for m in 1 2 3
do
    s="$out/tails54-$m"
    taskset -c 0,2,4 python3 -BuS "$tools/profile.py" run --work "$work/profile" \
        --mode "$m" --output "$s" > "$s.log" 2>&1
    python3 -BS "$tools/profile.py" check --mode "$m" --output "$s"
done
~~~
