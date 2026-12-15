# AVX-512 VNNI on partial Q8_0 prompt groups

[Paired timings](summary.md) · [Kernel and guard evidence](native/receipt.json) · [Source changes](trial.patch) · [Prior full-panel study](../q8-prompts.md)

This experiment tests mapped Qwen3 0.6B Q8_0 prompts whose final group contains 12–15 tokens. The current kernel processes 16 tokens together and sends the remainder to the row kernels. The [experimental patch](trial.patch) can repeat the last real input into up to four unused lanes in private scratch. It writes only the requested outputs. A 12-token prompt pays for four extra lanes. At 28 tokens the same three prepared weight rows can serve both the full group and the partial one. The patch is opt-in and this study changes no runtime default.

## What the measurements cover

Each file contains one model process on an AMD EPYC 9V74 Linux VM. Three workers use guest CPUs 0, 2 and 4, strict affinity and polling disabled. All arms share one mapped GGUF, one 4,096-position context and one pool. The logical batch and microbatch limits are 256. Repacking and GPU layers are disabled.

* The [probe](model.cpp) creates a database troubleshooting prompt for each length and tokenizes it once. The original IDs are in the raw files. It clears the KV cache before every prompt, requests the last score row and checks the raw greedy winner. The two-step diagnostic also feeds the winner back and checks the next score row. It ignores EOS.
* A GNU linker wrapper permits the opt-in switch only in B. The baseline A uses the same binary, including its tensor checks and instrumentation. The two arms compare scheduling inside this build. The study cannot measure the cost of compiling the new dispatch code relative to another executable.
* Each length gets one A then B warm-up. Measured rounds rotate the starting prompt and alternate which arm runs first for each length. Timers cover `llama_process` through synchronization. They exclude loading, KV reset, tokenization, batch preparation, score reads and greedy selection. Worker affinity, geometry and panel accounting add work inside the timers. Only B enters the partial-panel counter.
* Each trial checks every requested FP32 value byte for byte against the first A result for that length. The saved SHA-256 covers all steps in order. The reference is the warm-up in this process. Comparisons across lengths, against unmodified llama.cpp, and at earlier prompt positions are outside this test. The short control prompts and the extra singleton step expose unrelated timing variation.

## Check the dispatch

There are 28 attention layers with four projections each. Only 27 feed-forward layers evaluate all prompt positions because the last one receives one position. Each has three projections. All 193 mapped Q8_0 products reach all three workers, giving 579 observed matrix visits per prompt. See the [model shapes](../avx512/profiles/qwen3-0.6b-cpu.json) and [b13171 graph](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/qwen3.cpp).

The [auditor](proof.py) reconstructs each worker’s four-row partition and divides it into at most 128 rows per strip. For `k` 32-element blocks, `m` rows and `g` groups, scratch use is `208*k + g*(576*k + 64*m)` bytes. A strip holds at most four groups and 144 KiB. If the partial ending cannot fit, the ordinary kernel may take one or more full groups before retrying the shorter ending. Each eligible B prompt requires 2,799 accepted calls. Some longer prompts require extra attempts. The MAC counter counts real rows and columns in accepted calls and excludes padded lanes and fallback work. A, single-token generation and controls at 11, 16, 27 and 32 tokens must never use the new helper.

The [guard](guard.cpp) compares with the linked stock Q8_0 row dot, including signed extremes, exact cancellation and four MXCSR rounding modes. Protected pages follow the weight rows, inputs, destinations and descriptor list. A −128 activation in the last block must reject a pending group before the first store. The enabled guard checked 96 matrix cases and 705,676 FP32 results. Its 569 decline checks include output canaries and invalid argument checks. The 1,257 attempts and 318 accepts count calls to the wrapped helper. The counters describe different operations.

The new helper requires a plain CPU or CPU_Mapped tensor, valid strides and no extra descriptor. A CPU_REPACK-tagged allocation with ordinary bytes tests exclusion only. The [16 negative configurations](check.sh) cover the disabled switch, malformed value, stock and narrower ISA controls, alternate layouts and disabled kernel dependencies. The AVX2 control runs on the same host.

## Audit saved data offline

Use Python 3.11 or newer from the repository root. The checks need neither weights nor a compiler. They verify original bytes, schedules, transcripts, score identities, panel counts and all derived tables. They cannot regenerate floats from hashes or independently observe the live worker affinities. Add `--complete` to require the two-step diagnostic, short prompts and longer tails.

~~~bash
d=results/desktop/q8-tails
python3 -BS "$d/archive.py"
python3 -BS "$d/test_archive.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat the experiment

Use Linux x86-64, AVX-512 VNNI, CPUs 0, 2 and 4, GCC 14.2, GNU ld, CMake 3.24+, Ninja and OpenSSL development headers. The recorded CPU source revision is [567c6bc](https://github.com/simonsickle/llmcpu/commit/567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a). The build uses the [desktop dependencies](../../../DESKTOP.md#linux-x86-64) and the pinned [GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a).

The source archive stores two empty diff context lines without their single space. The staging command restores those spaces and verifies the exact original patch and harness bytes. Use a new disposable directory. A fresh link may change the executable hashes. The original launcher can audit a fresh run with `--audit`. The archive accepts only the recorded binary.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/q8-tails"
work=$(mktemp -d)
s="$work/source"
trial="$work/trial"
mkdir "$s"
python3 -BS "$d/archive.py" --stage "$trial"
git archive "$(cat "$trial/revision")" scripts src/desktop tests | tar -x -C "$s"
cd "$s"
sha256sum -c "$trial/base.sha256"
git apply "$trial/candidate.patch"
sha256sum -c "$trial/candidate.sha256"
export JOBS=3 OPENBLAS_NUM_THREADS=1
bash scripts/build_desktop.sh
python3 scripts/fetch_desktop.py qwen3-0.6b
b=build/linux
g="$work/probes"
env -i PATH="$PATH" LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_Q8_TAIL=1 "$b/bin/check-kquants"
bash "$trial/build.sh" "$s" "$b" "$g"
bash "$trial/check.sh" "$g" "$work/checks"
measure=(taskset -c 0,2,4 python3 -BuS "$trial/run.py" --exe "$g/model")
"${measure[@]}" --out "$work/smoke.json" --rounds 2 --steps 2 --lengths 12 16 28 31
"${measure[@]}" --out "$work/main.json" --rounds 8 --steps 1
"${measure[@]}" --out "$work/long.json" --rounds 8 --steps 1 --lengths 44 47 60 63 76 95
for f in "$work"/{smoke,main,long}.json
do
    python3 -BS "$trial/run.py" --audit "$f"
done
~~~

For additional original captures use `archive.py --import-dir DIRECTORY` with `q8tails54-smoke.json`, `q8tails54-main.json` or `q8tails54-long.json` and their adjacent same-stem console logs. It verifies any prior archive first and refuses changed replacements.
