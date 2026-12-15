# Does splitting K=8,960 speed up mapped Q4_0 prefill?

This experiment compares two paths inside the same llama.cpp b13171 process. It measures a warm, full prompt for Qwen2.5 1.5B Q4_0 with three CPU workers on an AMD EPYC 9V74 Linux VM. The test isolates the feed-forward projection from 8,960 values down to 1,536. The AVX-512 VNNI kernel fits its input panels and partial sums in the existing 144 KiB per worker. The in-process timer excludes startup and generation.

## Observed on one host

The measured split path improved warm prefill at both lengths in [this run](p20.json). The wall and CPU columns give paired speedups and counts of faster pairs. The block column uses elapsed time for each group of four calls. The two timing columns in milliseconds give medians for each arm. Their ratio can differ from the median paired speedup.

| Prompt | Usual ms | Split ms | Wall | CPU | Block |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1,356.1 | 1,246.9 | 1.110× (18/20) | 1.109× (18/20) | 1.092× (10/10) |
| 256 | 2,713.4 | 2,437.5 | 1.107× (19/20) | 1.106× (19/20) | 1.111× (10/10) |

Both orders favored the split path by median elapsed and CPU time. All timed trials reported zero page faults. A separate [fresh-process llama-bench comparison](large42-128.json) at 128 tokens gave 0.975× (4/9). The in-process gain should not be extrapolated to fresh launches.

The [warm-server study](server/README.md) measured uncached 16-token completions after one short warmup. With 128 and 256 input tokens, the median paired first-token speedups were **1.104× (18/24)** and **1.084× (18/24)**. The corresponding whole-request ratios were 1.043× (15/24) and 1.077× (20/24). The 15-token control used neither wide prompt kernel yet gave 1.029× (14/24) for the first token and **1.112× (14/24) for the whole request**. That control exceeds both longer whole-request ratios, so this run cannot establish an end-to-end gain from splitting.

### Short prompts and partial panels

The [threshold study](boundary/summary.md) checks 20 warm pairs at each of nine lengths. At 16 and 64 tokens, splitting won 14 of 20 pairs with median speedups of 1.072× and 1.074×. At 31 tokens, 15 columns still ran through the ordinary kernel and splitting won only 8 pairs (0.966×). Every call reproduced the 151,936 final scores for its input. The 15-token control used the same path in both arms and gave 0.987×.

The three separate fresh-process rotations at 31 tokens gave 1.223×. At 509 tokens the prompt ratio was 1.030× and the unchanged generation path gave 0.622×. The variation and disagreement between workloads leave the 16-token gate unchanged. See the [measurement protocol and checks](boundary/README.md).

The [partial-panel study](partial/README.md) tries padding 12–15 remaining columns inside the AVX-512 scratch buffer. It checks the ordinary products and K=8,960 products separately. The released path still uses the ordinary row kernel for these short tails.

With both kinds of padding enabled, [warm prefill](partial/summary.md) ran at 0.795× on 12 tokens and 0.846× on 15 tokens. The same option reached 1.149× on 31 tokens and 1.157× on 63 tokens. Both launch orders favored padding at those two longer lengths. A 28-token prompt gave only 1.017×. These runs compare a single in-process switch and include no generation timing.

## Check an existing report offline

Use Python 3.11+ from this directory. The tests and checker require no model or compiled code.

~~~sh
python3 -B test_experiment.py
python3 -B experiment.py check p20.json
python3 -B check_fresh.py
~~~

The checker validates the recorded settings, fixed input token digests, profiler source digest, dispatch markers, per-call counters and order, then recalculates all summaries. The recorded executable, archive and score hashes are identifiers. The offline checker cannot regenerate them. Add `--reference p20.json` when checking another report to require matching token IDs and final logits by digest.

## Reproduce

Use a fresh disposable checkout of llmcpu revision `e33bf9e6df8cafbf4f774a76608bbd73a14aa5842d5b5266e07b2f502ce3b322`. Copy this experiment directory into it as `experiments/q40-split`. Run from the checkout root. The native experiment requires x86-64 Linux, AVX-512 VNNI, CPUs 0, 2 and 4, GNU linker wrapping, C++17, OpenSSL development headers and the normal desktop build tools. The patch installs the experimental dispatch and tests in that checkout only. If the same candidate is already present, skip the patch step.

~~~sh
EXP=experiments/q40-split
git apply --check "$EXP/candidate.patch" && git apply "$EXP/candidate.patch"
bash scripts/build_desktop.sh
LLMCPU_AVX512=1 build/linux/bin/check-kquants --q40-prompt256
python3 -B scripts/fetch_desktop.py qwen2.5-1.5b-q4-0
python3 -B "$EXP/experiment.py" build --desktop build/linux
taskset -c 0,2,4 python3 -B "$EXP/experiment.py" run --out build/retest.json
python3 -B "$EXP/experiment.py" check build/retest.json --reference "$EXP/p20.json"
~~~

For a short correctness check, use `--lengths 128 --pairs 2` on both run and check. The default run uses 20 pairs at each length with thread-pool polling set to 50. Use `--poll 0` on both commands for a separate sensitivity check. To test a revision, rebuild the desktop archives and use a fresh `--work` directory for both build and run. Retain the monitored gate and panel contract, or adapt the profiler and checks explicitly.

## Replay the fresh-process control

After the patched build above, compile a separate unmodified b13171 logit checker and run the same benchmark flags. The [saved proof](large42-proof.json) covers 69,282,816 FP32 logits at 456 positions across four modes. This check uses different inputs from the in-process profiler.

~~~sh
cmake -S src/desktop -B build/upstream -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build build/upstream --target check-desktop-logits
taskset -c 0,2,4 python3 -B scripts/bench_avx512.py qwen2.5-1.5b-q4-0 \
  --bin-dir build/linux/bin --reference-dir build/upstream/bin --threads 3 --mask 0x15 \
  --no-repack --compare-q40-large --prompt 128 --generate 16 --rounds 9 --repeats 2 \
  --out build/fresh.json
~~~

The checker runs before timings. Add `--check-only` with a fresh output path for the proof alone. Each round rotates stock, split and split-disabled launches. Each process warms up and supplies two rates per phase. Take the median rate per launch, divide split by split-disabled, then take the median of nine ratios. The unchanged 16-token generation control gave 0.979× (3/9). The offline `check_fresh.py` validates the archived proof identity, metadata, rotation and traces and recalculates both phases.

## Read the comparison

* A calls the usual 4-row × 8-token kernel for K=8,960. B uses a 3-row × 16-token kernel twice per panel and carries FP32 partial sums across K slices. The link wrapper requires that the real gate is eligible, then suppresses it only for A. Other layers, mapped weights, affinity and thread pool stay fixed. Counting B panels adds some overhead.
* Each length has its own process and deterministic token suffix. One A and one B warmup precede alternating ABBA and BAAB blocks. Each call clears logical KV state and prepares the batch before the clocks. Timings cover prompt evaluation and synchronization. Every trial checks all 151,936 final-position FP32 scores byte for byte against the first A result. Earlier positions are not scored.
* The final layer selects one token before its feed-forward network. The other 27 down projections inspect the gate on three workers, giving 81 checks per call. Each enabled worker processes eight 60-row slabs and one 32-row slab per projection, taking 32 tokens at a time. This requires 2,916 B panels at 128 tokens, 5,832 at 256, and zero in A.
* The primary ratio is the median of adjacent A/B times. Above 1 favors B. Check both pair orders and the median of four-call blocks, each using total A time divided by total B time. All samples remain in the report. Process CPU time includes worker polling. Occupancy divides CPU time by three times elapsed time. Context switches, faults and optional per-worker Linux runqueue delays are measured just outside the clocks.
