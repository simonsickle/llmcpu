# Mapped Q4_0 at the 16-token split threshold

[Checked results](summary.md) · [Capture and input fingerprints](manifest.json) · [Original warm experiment](../README.md)

This extension measures Qwen2.5 1.5B Q4_0 on an AMD EPYC 9V74 Linux VM. The production gate applies to a mapped Q4_0 product with 1,536 output rows, width 8,960 and at least 16 input columns. Each comparison uses three CPU workers on guest CPUs 0, 2 and 4, no GPU layers and no repacking. The in-process profiler and fresh-process benchmark use different workloads. Compare A and B within a series.

## How the warm profiler isolates the gate

The [generator](generate.py) applies a checked source overlay to the [original C++ profiler](../profile.cpp). The [link wrappers](panels.inc) affect only the profiling executable. Both arms ask the actual gate whether the production kernel is available. A suppresses the eligible branch. B permits it. Neither arm can force an unavailable kernel. At 15 tokens the shape test rejects the product before either gate call, providing a control with identical dispatch.

One model process handles one length. The launcher tokenizes the published 128-token workload, verifies its original digest and uses the last N token IDs. Each report stores the complete 128-token basis. The auditor checks both the basis and exact suffix digests. The suffixes share an ending. They are separate from llama-bench inputs and do not test answer quality.

Both arms share mapped weights, a strict three-worker thread pool with polling 50, the same inputs and the same context. The logical batch and microbatch equal N. The physical context is padded to 256 positions. Before each prompt the driver synchronizes, clears logical KV state and prepares the token batch. The wall and process CPU clocks cover the prompt evaluation and synchronization. The process counter includes worker polling. Linux runqueue counters are optional. Faults and context switches are recorded outside the clocks. Output comparisons and hash generation are also outside the clocks.

A warmup in A establishes a finite reference over all 151,936 FP32 values at the final position. The warmup in B and all 40 timed calls must match that array byte for byte. Earlier positions have no requested output vector. The first A reference has its own digest and top ID in each report. Repeated comparisons against the same input are checks for stability. They are not independent prediction tasks.

Twenty adjacent pairs alternate in ABBA and BAAB groups of four calls. For each pair, a ratio above one means B took less time. The report gives separate medians of arm times and of paired ratios, per-order medians and win counts. The four-call statistic divides total A time by total B time in each block. Each length gets a separate process. All samples remain available in the JSON.

## Dispatch and ABI evidence

The compiled C++ signatures are checked against `src/desktop/rows.h`, including the layout of the input and output pointer pair. The build checks the original and wrapped C symbols in the linked executable and records the four static archive digests. Runtime checks verify the mapped inputs, worker count, thread affinity, Q4_0 and Q8_0 strides, FP32 output stride, per-panel activation and output addresses and actual panel return widths. These are Linux x86-64 C interface checks. The [production build evidence](../../repacked-q4/rebuild/README.md) covers separate assembly calling-convention and model parity tests.

The model selects the final token before its last feed-forward network. The other 27 layers each call the target once on three workers, so every arm requires 81 measured projection visits, even at PP15. Lengths of at least 16 must make 81 gate checks. Each enabled worker processes 512 rows as eight full slabs of 60 rows and one tail of 32 rows. Every 16-token or 32-token group therefore causes 648 full-panel and 81 tail-panel calls per prompt. A residual under 16 goes through the ordinary rows path. Timed counter and pointer checks add a small amount of work to the split path.

| Prompt tokens | Gate checks | B ×16 calls | B ×32 calls | B remaining ordinary columns |
|---|---:|---:|---:|---:|
| 15 | 0 | 0 | 0 | 15 |
| 16 | 81 | 729 | 0 | 0 |
| 17 | 81 | 729 | 0 | 1 |
| 24 | 81 | 729 | 0 | 8 |
| 31 | 81 | 729 | 0 | 15 |
| 32 | 81 | 0 | 729 | 0 |
| 33 | 81 | 0 | 729 | 1 |
| 48 | 81 | 729 | 729 | 0 |
| 64 | 81 | 0 | 1,458 | 0 |

## Verify existing records offline

Use Python 3.11 or newer from the repository root. Neither command loads weights or compiles code. The first checks the published subset. Add `--complete` to require all nine warm and five fresh lengths. The second uses in-memory fixtures to reject incorrect gates, panels, sample orders, identities, markers and summaries.

~~~bash
d=results/desktop/q40-split/boundary
python3 -BS "$d/publish.py"
python3 -BS "$d/test_boundary.py"
~~~

The offline checks recompute every summary and comparison from the retained records. They cannot recover original logits, independently observe affinity or reconstruct machine code from its digest.

## Repeat the warm runs

Use Linux x86-64 with AVX-512 VNNI, GCC, a GNU-compatible linker, GNU nm, OpenSSL development headers and the [desktop build tools](../../../../DESKTOP.md). Keep the boundary directory inside the original repository. Export a clean source tree for production revision `567c6bc`. That revision already contains the split kernel.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/q40-split/boundary"
work=$(mktemp -d)
source="$work/source"
mkdir "$source"
git archive 567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a \
    src/desktop tests scripts | tar -x -C "$source"
bash "$source/scripts/build_desktop.sh"
python3 "$source/scripts/fetch_desktop.py" qwen2.5-1.5b-q4-0
python3 -BS "$d/boundary.py" build --source "$source" --desktop "$source/build/linux" --work "$work/profiler"
taskset -c 0,2,4 python3 -BuS "$d/boundary.py" run --source "$source" \
    --work "$work/profiler" --output "$work/warm"
python3 -BS "$d/boundary.py" check --output "$work/warm"
~~~

The measured production commands additionally pass `--production` to build, run and check. This requires the exact companion executables from the [recorded Linux build](../../repacked-q4/rebuild/binaries.json). A fresh build may have different binary hashes. For a short exercise use `--pairs 2 --lengths 15 16 17 32 48 64` on both run and check, and a separate output directory. To compare a fresh report with saved scores, add `--reference DIR` to check for a set of lengths present in both directories. Each run creates one new `ppN.json` per length and refuses to overwrite an earlier report.

## Repeat the fresh controls

The separate [fresh checker](fresh.py) pins the [69,282,816-value production proof](../../repacked-q4/rebuild/q40.json), exact production binaries, rotation order, prompt-specific AVX-512 traces and summary arithmetic. Its full-logit checker input covers 456 positions independently of the timed lengths. Each job runs the stock control, split enabled and split disabled in three rotated orders, one warmed prompt and one eight-token generation sample per arm per round. Generation helps identify variation unrelated to this prompt kernel.

After building the same CPU revision as above, build the b13171 reference and run the original benchmark driver. Give each repetition a fresh directory.

~~~bash
cmake -S "$source/src/desktop" -B "$source/build/upstream" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build "$source/build/upstream" --target check-desktop-logits --parallel 3
mkdir "$work/fresh"
for n in 16 17 31 48 509
do
    taskset -c 0,2,4 python3 -Bu "$source/scripts/bench_avx512.py" qwen2.5-1.5b-q4-0 \
        --bin-dir "$source/build/linux/bin" --reference-dir "$source/build/upstream/bin" \
        --threads 3 --mask 0x15 --no-repack --compare-q40-large --prompt "$n" \
        --generate 8 --rounds 3 --repeats 1 --out "$work/fresh/split50-$n.json" \
        > "$work/fresh/split50-$n.log" 2>&1
done
~~~

Only the original production captures pass the strict executable identity check in `fresh.py`. Use `python3 -BS "$d/fresh.py" "$d/raw" --lengths 16 17` to verify the first two existing records. For additional original records use `publish.py --add` followed by the JSON paths. The importer checks matching fresh console logs when present, preserves original bytes, refuses changed replacements, and regenerates the manifest and tables.
