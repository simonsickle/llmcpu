# Full-model VBMI protocol

This test uses the [pinned GPT-OSS 20B MXFP4 GGUF](../../../../scripts/fetch_desktop.py). The file is 12,109,566,624 bytes. The [candidate](../candidate.patch) applies to llmcpu revision 567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a. Both CPU builds use [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/tree/88405c1afe4557e6e90e078650d94d61a3a568aa).

## Model and controls

* Three independent checker processes load the same mapped file. The reference is a separate build of the upstream CPU backend. The two local arms use the same checker and differ only in the VBMI setting. All checker processes disable CPU repacking. The runner verifies the entire GGUF and hashes the model, checkers and server before each stage.
* Both local arms use LLMCPU_STOCK=0, LLMCPU_AVX512=1 and dispatch tracing. Only the candidate receives LLMCPU_MX_VBMI=1. The runner clears inherited LLMCPU, GGML and LLAMA switches. Unsupported processors keep the original backend, so the evidence collector rejects a candidate that lacks dispatch markers.
* The x1 and x2 markers represent the specific AVX-512 VBMI row kernels for a 2,880-element input. The selection checks the CPU feature bits, the configured backend, the row shape, the eligible block count and activation preparation. The markers are emitted once per process for each selected kernel. They give no per-layer or per-token call counts. The ordinary MXFP4 and Q8_0 row markers remain required. CPU_REPACK buffers, packed kernels and VBMI markers in either control invalidate the trial.
* The full study uses chunks of 1, 3, 4, 7, 8, 17, 32, 128 and 256 IDs. Each chunk returns all its outputs. All 456 positions must agree with b13171, including complete per-position FP32 digests and the aggregate score fingerprint from the [earlier mapped layout study](../../avx512/gpt-oss-20b-layouts.json). The candidate must reach both x1 and x2. An expert may receive two vectors in a much wider batch.
* The step study uses the first 32 input IDs of the same sequence and compares the next 16 singleton score vectors. In a history study the checker consumes the exact prompt IDs from a timing run and the delivered output except the last token. Its greedy winners must reproduce output IDs 2 through the end. The first token comes from the final prompt row and is compared by its delivered ID during server testing. The checker discards its prompt scores in the two prefix modes.
* For step, history and server runs, x1 is mandatory. The initial prompt can also route pairs to an expert. x2 is recorded whenever reached. These traces cannot establish which prompt token selected an expert. The full check provides the separate mandatory proof of x2 dispatch.

## Build

Use Linux x86-64 with AVX-512 VNNI and VBMI, Python 3.11 or newer, the [desktop build tools](../../../../DESKTOP.md#linux-x86-64) and Bash. Keep this study available outside a fresh candidate checkout. From the directory containing this file, set STUDY to its absolute path and SRC to the candidate checkout. Apply the top-level [build instructions](../README.md) for the exact revision and patch. The original run used three logical CPUs, 0, 2 and 4. If using a different three-CPU set, apply the same choice throughout your study.

Once the source and dependencies are available, the following commands illustrate the two CPU builds. The upstream build selects LLMCPU_REFERENCE_ONLY and bypasses the accelerated GGML backend. The candidate checkout must contain the expected model under its models directory. The fetch helper is an optional one-time download.

~~~bash
set -eu
STUDY=$PWD
cd "$SRC"
SRC=$PWD
python3 scripts/fetch_desktop.py gpt-oss-20b
cmake -S src/desktop -B build/upstream -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build build/upstream --target check-desktop-logits --parallel 3
cmake -S src/desktop -B build/vbmi -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=OFF
cmake --build build/vbmi --target check-desktop-logits llama-server --parallel 3
~~~

## Run

Use one model process at a time and a new filename per trial. A cooperative lock on the model descriptor prevents concurrent copies of this runner from evaluating the same file. Failed launches leave a journal for diagnosis. The runner refuses to append a retry. A new build on another host can produce different executable hashes. A timing study must use the same host, CPU IDs, policy, binaries and model as its two score checks.

~~~bash
out=$SRC/local-runs/vbmi-model
mkdir -p "$out"
run=(taskset -c 0,2,4 python3 -BuS "$STUDY/run.py" --repo "$SRC"
     --bin-dir "$SRC/build/vbmi/bin" --reference-dir "$SRC/build/upstream/bin")
checks=(--step "$out/step.json" --full "$out/full.json")
"${run[@]}" step --out "$out/step.json"
"${run[@]}" full --out "$out/full.json"
python3 -BS "$STUDY/audit.py" "${checks[@]}"
"${run[@]}" time "${checks[@]}" --prompt 32 --steps 32 --repeats 2 --rounds 4 --out "$out/time.json"
"${run[@]}" history "${checks[@]}" --timing "$out/time.json" --out "$out/history.json"
python3 -BS "$STUDY/audit.py" "${checks[@]}" --timing "$out/time.json" --history "$out/history.json"
python3 -BS "$STUDY/journal.py" "$out"/*.json
~~~

The example uses one 32-ID prefix and requests 32 generated IDs. The runner also supports a 128-ID prefix. Each saved timing report contains the requested shape and repeat count. Its prompt must exactly match the beginning of the full score input.

## Interpreting timings

An untimed candidate process first answers one request. Its kernel markers, IDs and text digest become the comparison for the timing runs. The server launches with automatic warm-up disabled. Both arms use the verified GPT-OSS rollback shortcut to avoid the separate two-token startup probe. Both disable prompt reuse and drafting, use greedy generation and ignore EOS at the fixed output length. The runner independently compares the server's delivery markers with every streamed token.

The first request of each measured process is its explicit warm-up. Further requests repeat the same work. The runner averages those warm requests within a process, alternates the two process orders, and computes the median of control time divided by candidate time within pairs. A repeated request counts toward workload and has no status as an extra independent pair. The guest's page cache can vary. No pages are forcibly evicted. Model hashing and the preceding server can affect first-request latency.

Client first-ID and reply times use a monotonic clock. The warm tail begins when the first output arrives, leaving one fewer decode interval than generated IDs. Server prompt and prediction timers are separate. Launch-to-first-ID and launch-to-first-reply timings include setup. Resident memory, faults and process read-byte counters are Linux process samples. Peak RSS does not include all file cache charged to a guest.

## Archive checks

The JSON reports have companion .rows launch journals. The report builder compares every original journal with a byte-for-byte reconstruction before archiving. It preserves the JSON and stores both digests in the manifest. Offline replay regenerates the journals and checks those hashes. The included test programs exercise trace, delivery, order and score failures using synthetic data.

~~~bash
python3 -BS "$STUDY/report.py" --out "$out/first" --add "$out/step.json" "$out/full.json"
python3 -BS "$STUDY/report.py" --prior "$out/first" --out "$out/complete" --add "$out/time.json" "$out/history.json"
python3 -BS "$out/complete/report.py" --patch "$STUDY/../candidate.patch" --check
python3 -BS "$STUDY/fixtures.py"
python3 -BS "$STUDY/test_runner.py"
python3 -BS "$STUDY/test_report.py"
~~~
