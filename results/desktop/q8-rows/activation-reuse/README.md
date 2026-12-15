# Reusing Q8_0 activations during token generation

[Results](summary.md) · [Capture identities](receipt.json) · [Checksums](SHA256SUMS)

This experiment checks whether the same quantized activation can serve every output strip handled by one worker during one AVX-512 matrix call. The worker prepares a fresh panel for the next projection, even if GGML recycles the activation address. Both models use their original mapped GGUF weights. The experiment links private test executables against the existing CPU libraries and leaves runtime defaults unchanged.

## What changed

The [row queue](../../q8-rows.md) normally targets up to 128 rows per ticket. The full-width path prepares a signed correction and activation for each ticket. [The proposed helper](q8single.hpp) puts that preparation before the ticket loop. It uses 96 bytes per block and reserves 12 KiB per active worker on the stack. The original eight-row kernel and FP32 accumulation order are unchanged. The [earlier x32 layout](../../q8-head/README.md) tested a persistent additional copy of the vocabulary weights. This experiment keeps the original rows.

The [Qwen3](../../avx512/profiles/qwen3-0.6b-cpu.json) and [GPT-OSS](../../avx512/profiles/gpt-oss-20b-mapped.json) operator profiles attributed approximately 20.1% and 17.3% of decode operator time to their vocabulary projections. The second intervention increases the ticket limit to 512 on those large matrices. This gives the eight streams about four times as many iterations before resetting. Fewer tickets can also reduce opportunities to balance workers.

| Arm | Shared Q8_0 projections | Vocabulary ticket limit |
| --- | --- | ---: |
| Current | Original dispatcher and preparation per ticket | 128 |
| Reuse | Prepare once per projection and worker | 128 |
| Head 512 | Original preparation per ticket | 512 |
| Both | Prepare once per projection and worker | 512 |

Other projections keep the original 128-row target. The counter starts at the worker count after GGML's conversion barrier. The probe never resets it inside a live graph. GPT-OSS's 512-row key/value projections keep their original static assignments. Its routed MXFP4 experts and FP32 routers are unchanged. The head-only arm checks for −128 before changing ticket ownership and then uses the production dispatcher on each ticket. The reuse arms perform that check while preparing the panel. Declining a new schedule must leave all outputs and the shared counter untouched.

## Checks and timing

The [direct guard](guard.cpp) compares against linked `stock_q8` under all four rounding modes. It uses protected pages, forced uneven ticket claims, an output sentinel, missing scratch, a missing thread pool, same-address input replacement and a final-block −128. Eleven fresh processes exercise incompatible settings. The [build transcript](native/build.log) retains the original guard lines. [The file list](native/driver.sha256) records absolute paths on the capture machine. Offline verification binds the corresponding source basenames here.

[The model probe](model.cpp) runs full Qwen3 0.6B Q8_0 and GPT-OSS 20B MXFP4 models. It checks each intercepted weight address and dimensions against b13171's own mapped tensor inventory. It requests CPU-only mmap, disables repacking, pins three workers to logical CPUs 0, 2 and 4, and uses poll level zero, context 512 and batch and microbatch 64. An eight-token prompt suffix initializes an empty logical KV cache for every trial. The next input is the preceding raw argmax. EOS never shortens a trial. Every score vector must be finite and match the original dispatch byte for byte. The report includes the prefix IDs, winners and per-position SHA-256 digests. These checks compare with the linked llmcpu baseline.

* **Trace** wraps the dense dispatcher, physical activation packing and eight-row function via GNU ld. It checks each projection, worker, ticket start and actual kernel count. Each trial has two singleton graphs after prefill. The four arms each repeat the original reference trial. No timing intervals are collected.
* **Time** keeps the matrix wrapper and admission checks in all arms. It drops the two kernel wrappers and disables tracing. Every timing report must reference a matching trace from the same model and build. The first three vectors also match the trace by digest. A baseline reference and one warm-up per arm precede four timed rounds. A Williams design balances positions and within-round predecessors across the four arms. Eight sequential singleton graphs per trial give 32 timed graphs per arm.
* Wall time and process CPU time cover `llama_process` through synchronization. Loading, prefix work, KV reset, score reads, verification, greedy selection and hashing are outside the timing interval. Report ratios divide the earlier schedule's time by the candidate's within the same round. These short, repeated sequences on one host measure graph execution. Any claim about request latency would require unwrapped server trials on representative prompts.

## Offline validation

The driver reads the complete GGUF for SHA-256 verification before loading it. The resulting runs can have warm file-system pages and exclude cold startup.

Run in this directory with Python 3.11 or later. No binaries or models are required.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS test_archive.py
python3 -BS archive.py
~~~

The archive verifies exact sources, native receipts, build and binary identities, marker coverage, worker placement, paired order, clocks, repeated score digests, trace links, console output and summary calculations. `--complete` requires trace and timing captures for both models. `--source DIR` also checks the pinned files in a source checkout with b13171 installed. The model-level byte comparisons occur during capture. Offline validation checks their records.

## Reproduce on Linux

The [receipt](receipt.json) distinguishes the native build tree `2bb15512` from the published commit's tree `2d589995`. Both have the same `src/desktop` subtree `16d73249`. The archived library and executable digests identify the actual linked files.

The source baseline is [522acd6](https://github.com/simonsickle/llmcpu/commit/522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384) with [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/commit/88405c1afe4557e6e90e078650d94d61a3a568aa). Set `d` to the absolute path of this experiment in the checkout containing the archive. In a checkout matching [the input hashes](source.sha256), prepare a Linux CPU Release build under `build/linux` and both GGUF aliases under `models/` following [the desktop guide](../../../../DESKTOP.md). The probe needs x86-64 Linux with AVX-512 VNNI, GNU C++, GNU binutils, OpenSSL development headers, available CPUs 0, 2 and 4, and sufficient memory for the model. The measurements use three dedicated workers. Avoid overlapping runs.

~~~bash
set -euo pipefail
mkdir -p local-runs
out=$(mktemp -d -p local-runs)
g="$out/probe"
python3 -BS "$d/archive.py" --source .
taskset -c 1 bash "$d/build.sh" "$g"
bash "$d/guard.sh" "$g"
for m in qwen3-0.6b gpt-oss-20b
do
    tag="$out/q8single62-$m"
    taskset -c 0,2,4 python3 -BuS "$d/run.py" trace "$m" --work "$g" --steps 2 \
        --out "$tag-trace.json" >"$tag-trace.log" 2>&1
    python3 -BS "$d/run.py" audit "$tag-trace.json" | cmp - "$tag-trace.log"
    taskset -c 0,2,4 python3 -BuS "$d/run.py" time "$m" --work "$g" \
        --proof "$tag-trace.json" --steps 8 --rounds 4 --out "$tag-time.json" >"$tag-time.log" 2>&1
    python3 -BS "$d/run.py" audit "$tag-time.json" --proof "$tag-trace.json" | cmp - "$tag-time.log"
done
~~~

Fresh builds may have different binary digests. The individual `run.py audit` checks use the new build metadata. The historical importer `archive.py --add FILE.json ...` accepts only captures with the archived build identities and matching console logs.
