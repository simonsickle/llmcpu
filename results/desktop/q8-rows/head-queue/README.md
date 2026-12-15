# Vocabulary-only Q8_0 queue replication

[Validated records](summary.md) · [Earlier Q8 experiments](../activation-reuse/README.md)

Recheck the measured experiments from the repository root with Python 3.11 or newer. The archived tests use the adjacent activation study to validate both model identities, prompts and early score hashes.

~~~bash
d=results/desktop/q8-rows/head-queue
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_run.py"
python3 -BS "$d/verify.py"
~~~

The checks read the original JSON, reconstruct each console transcript, and compare the stored driver and guard digests against the supplied code and original guard output. No server or weights are needed. Add --complete to require both timing series.

This second experiment isolates the output projection scheduling question raised by the earlier four-arm probe. It keeps the model's original activation packing, byte-dot-product kernel and KV path. It makes no changes to the libraries, server, or previous study.

The executable intercepts only a single-token Q8_0 product that writes the complete vocabulary. The checked input/output shapes are 1,024→151,936 on Qwen3 0.6B and 2,880→201,088 on GPT-OSS 20B. For each measured arm it uses exactly the same row dispatcher, signed-code preflight, CPU mask, worker count and row-plan construction. The only intervention is the maximum row ticket size.

| Arm | Rows per ticket up to | Qwen3 tickets | GPT-OSS tickets |
| --- | ---: | ---: | ---: |
| A | 128 | 1,188 | 1,572 |
| B | 512 | 297 | 393 |

The GGML barrier initializes the shared counter. All workers examine the complete input before issuing a ticket. A signed −128 or an incompatible matrix rejects the experimental queue before a store. The original fallback remains available and a missed selection invalidates the trial. During warm-ups the observer checks the full set of ticket boundaries across all workers. Both measured arms omit the ticket observer and retain the same lightweight head, worker and ownership checks.

## Verification

The existing CPU Release libraries supply both schedules. The single binary includes synthetic guards and handles both models. Its guard checks width, padding, forced uneven claims, null pools, reference mode, worker limits, verification flags, signed-byte rejection in the last byte and recovery. Eleven guard processes include ten disabled controls.

For each GGUF the check run records the native eight-token prefix and 24 raw argmax steps, with no EOS stopping. One original reference and four validation trials in ABBA order compare all 25 full FP32 vectors byte for byte. The first nine vectors also match the prior [four-arm records](prior.json) by SHA-256, including the prefix and first eight singleton graphs. The driver verifies the 24 singleton graphs against the unchanged llama.cpp b13171 checker by replaying the exact input token IDs. It compares the raw little-endian output stream, including every input ID, winning ID and FP32 value. The output travels through a temporary memory-backed file descriptor. The upstream checker emits the prompt IDs and continuation scores only. Its protocol uses a 1,024-token context and batch 256. The original and replication probes use context 512 and batch 64.

## Timing protocol

Timing requires a successful check report for the exact executable, settings and model. Each model uses one warmed process, three workers pinned to CPUs 0, 2 and 4, mapped GGUF weights, CPU repacking disabled and polling level zero. Before measurement it performs a fresh native reference and four instrumented warm-ups in ABBA order. Every launch resets logical KV state, processes the same eight-token prefix and then runs 24 singleton graphs. Every vector must match the original reference and every reference digest must match the check run.

The timed portion contains 12 adjacent pairs. The first arm of each pair follows **ABBA BAAB ABBA**. Each arm is first six times and the sums of the pair indices for those two subsets are equal. All 24 measured sequences and all 576 singleton clock intervals are required. There are no discarded outliers. Wall and CPU clocks cover each singleton graph through synchronization. Tokenization, prefill, cache reset, the native reference, warm-ups, score comparisons, hashing and sampling are excluded. The resource field contains sums of minor faults, major faults, voluntary switches and involuntary switches during the measured graphs.

The primary statistic is the median across 12 paired ratios of A's total wall interval to B's total wall interval. A ratio above one favors B. The driver also prints both order splits, all-round totals, CPU ratios, the third and tenth ranked ratios, and a two-sided exact sign-test probability for non-tied pairs. With 12 independent continuous observations these ranks give a distribution-free 96.14% interval for a population median. Here repeated trajectories share a warm process and an input, so the ranks and sign test are descriptive. They do not establish a population-wide improvement.

## Run

From the pinned llmcpu root, use a fresh build directory and fresh output files. The script verifies the four original native library digests before and after linking. Compiler temporaries can use shared memory. The executable stays on the regular filesystem.

~~~bash
set -euo pipefail
d=results/desktop/q8-rows/head-queue
work=$(mktemp -d)
g="$work/build"
o="$work/output"
mkdir "$o"
TMPDIR=/dev/shm taskset -c 1 bash "$d/build.sh" "$g"
taskset -c 1 python3 -BS "$d/test_run.py"
for m in qwen3-0.6b gpt-oss-20b
do
    tag="$o/q8replica63-$m"
    taskset -c 0,2,4 python3 -BuS "$d/run.py" check "$m" --work "$g" \
        --out "$tag-check.json" >"$tag-check.log" 2>&1
    taskset -c 1 python3 -BS "$d/run.py" audit "$tag-check.json" | cmp - "$tag-check.log"
    taskset -c 0,2,4 python3 -BuS "$d/run.py" time "$m" --work "$g" \
        --proof "$tag-check.json" --out "$tag-time.json" >"$tag-time.log" 2>&1
    taskset -c 1 python3 -BS "$d/run.py" audit "$tag-time.json" --proof "$tag-check.json" | cmp - "$tag-time.log"
done
~~~

The default reference is `build/upstream/bin/check-desktop-logits`. Use `--reference-dir DIR` for a different location of that pinned checker. Model file hashes are checked before either phase, outside the timed interval. The individual audits are model-free and require the original captured JSON, matching probe sources and linked proof files.
