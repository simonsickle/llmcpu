# Worker-local MXFP4 panel protocol

## What the switch changes

The [patch](candidate.patch) applies to llmcpu `800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da` and uses llama.cpp b13171 at `88405c1afe4557e6e90e078650d94d61a3a568aa`. Both arms use mapped weights and the accelerated x86 CPU backend. The candidate sets `LLMCPU_MX_PANEL=1` alongside `LLMCPU_STOCK=0`. The experiment adds no new assembly instructions. It changes how often the existing AVX-512 VNNI preparation kernel runs in a raw GGML expert projection.

A gate or up projection uses one shared vector. A down projection selects a vector by route slot. GGML has already quantized F32 inputs and assigned expert IDs before the worker enters the selected expert’s ticket loop. Prequantized Q8_0 views use the source pitch. A worker prepares its own panel once, uses it for every ticket assigned to it in that loop and discards the pointer at the end of the iteration. It never assumes that an old activation is still valid because its address is unchanged.

The target shape has 2,880 input and output channels, 32 experts and four active slots. The specialized path accepts a single token, one or four input columns, MXFP4 weights with a 1,530-byte row stride and 45 tickets of 64 rows per expert. It requires the ordinary non-NUMA queue and up to eleven workers. With three workers and four different expert IDs, each worker prepares one panel per expert. This gives 12 assembly preparations and 180 tickets. Each panel contains 45 pairs of Q8_0 blocks at 192 bytes per pair in the existing thread-local scratch space. The three workers keep their usual 432 KiB combined allocation.

The [assembly preparation loop](../../../src/desktop/mxrows_512.inc) stores 64 bytes of codes, 64 bytes of corrections and two FP32 scales for each pair. One activation therefore writes 45 × 136 = 6,120 bytes into a slot with an 8,640-byte capacity. For the tested three-worker projection, avoiding 168 preparations removes 1,028,160 bytes of scratch stores. This is an instruction-level count. The data may stay in CPU cache, and the same four 4,406,400-byte weight matrices still feed each projection. The study did not measure DRAM traffic.

A repeated expert, a signed −128 code or an incompatible shape falls through to the usual execution path. A different expert in the same graph can still qualify. Missing routes stay zero. Reference mode, explicit strip queues and additional projection scales bypass the new ticket function. These checks retain GGML’s existing output placement and scale pass.

## Offline review

From this evidence directory, run

~~~bash
python3 -BS verify.py
python3 -BS report.py
python3 -BS test_report.py
python3 -BS fixtures.py
python3 -BS test_runner.py
~~~

The [build record](build.json) pins the original source, resulting tree and binary identities. The patch stores blank context lines without their leading space to keep it clean when committed as a text file. The verifier reconstructs the original Git patch bytes and checks their hash. It verifies the native transcript, all nine configurations and their preparation counts. The offline report builder recomputes the tables and source hashes, validates each score and timing record and reconstructs the model launch journals. Before archiving, the reconstructed journals must match the observed journals byte for byte. The [manifest](manifest.json) stores those journal hashes. Repeating the arithmetic requires a fresh native run.

### Rejected mock server diagnostic

After the native tests finished, the first in-memory fixture run stopped at [the recorded failure](rejected/traceback.txt). Host paths in the traceback were shortened to filenames. The [old synthetic marker generator](rejected/fixtures.py.txt) treated a server trace with a known input schedule as a checker trace and then appended the two server markers. The [old runner mock](rejected/test_runner.py.txt) made the same mistake. The audit rejected the extra checker-only marker. This failure was in simulated input generation. It produced no accepted model measurement.

The corrected [fixtures](fixtures.py) and [mock launcher](test_runner.py) select the server case explicitly. The assertion that rejects a checker marker on a server remains in place. The [archive regression checks](test_report.py) also recreate the original invalid combination and require the recorded error. No numerical tolerance or kernel selection rule was relaxed.

## Rebuild in isolation

Use a Linux x86-64 host with AVX-512 VNNI, CPUs 0, 2 and 4 available, Python 3.11 or newer, Git, CMake 3.24 or later, Ninja, GNU C and C++, and GNU ld with symbol wrapping. The archived run used GCC 14.2.0. The fixture pins its worker pool and verifies process affinity. Hosts with different logical CPU IDs need local changes to the fixture and run scripts, which changes the source fingerprints.

Start at the root of a full llmcpu clone. Choose a fresh build location on an executable filesystem.

~~~bash
set -eu
D=$PWD/results/desktop/mxfp4-panel
W=$(mktemp -d)/panel
bash "$D/build.sh" "$W"
~~~

[Build recovery](build.sh) exports the pinned revision with Git into a new source directory. On mirrors that assign different object IDs it looks up the commit by its subject and checks both original file hashes. It applies the experimental patch to that isolated source copy and checks all three modified files. It uses a local llama.cpp checkout if the pinned commit is available, otherwise it fetches that revision from GitHub. The reference target selects the repository’s early `LLMCPU_REFERENCE_ONLY=ON` exit before hook registration. The accelerated target builds the two model executables and the kernel tests. These instructions leave the current checkout unchanged.

The [native runner](native.sh) links [check.cpp](check.cpp) against the candidate CMake archives. It wraps the AVX-512 preparation function, the new per-expert entry point and the 64-row ticket function. Its guarded comparison repeats graphs with changed routes and input bytes at fixed addresses. Every output is checked bit for bit against the GGML mapped x86 row dot. The active run covers one and three workers, one and four slots and two passes over nine cases. The eight controls each run two cases in four worker and slot combinations. The runner verifies the native transcript and separately builds [flow.cpp](flow.cpp).

## Synthetic timing

Use the same shell variables as above. The fixture requires no model.

~~~bash
taskset -c 0,2,4 python3 -BuS "$D/flow.py" --binary "$W/native/flow" \
    --steps 12 --rounds 8 --out "$W/flow.json"
python3 -BS "$D/flow.py" --audit "$W/flow.json"
~~~

Nine anonymous read-only banks provide eight disjoint expert groups each. The generated matrices use the 17-byte MXFP4 format. In every pass, all 32 physical experts in each bank are visited exactly once across those groups. Twelve paired passes run in each process. Three of four selected IDs persist across successive steps and both arms receive the same new input data. The process alternates which arm runs first and reverses its starting arm on the next launch.

For the timing executable, a linker wrapper returns a null handle on control passes and calls the real preparation entry point on candidate passes. Both arms share the same binary, mapped data and thread pool. Untimed checks before and after the timed series require exactly 864 eligible worker calls per arm and all 864 accepted only for the candidate. Each paired pass compares all 72 × 4 × 2,880 output values. It samples three independent GGML row dots per selected expert, including the first and last rows. The report summarizes paired usual-to-candidate duration ratios within each process before taking the median across processes. Separate median times and total-duration ratios can differ from the median paired estimate.

## Full GPT-OSS 20B protocol

Use the [GGML GPT-OSS 20B MXFP4 release](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8). The single file is 12,109,566,624 bytes with SHA-256 `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`. The runner requires a single matching path under the isolated source’s models directory or LM Studio’s model directory. An existing GGUF can be linked into the new source directory. To acquire and verify the file with the repository helper, use

~~~bash
python3 "$W/source/scripts/fetch_desktop.py" gpt-oss-20b
~~~

Run the four model stages serially. Each invocation hashes the model and three executables, uses a cooperative model file lock, and checks the file identities, worker mask and host settings. The harness starts only one model process at a time. Hashing may warm file pages. Use a fresh filename after a failed trial and preserve the original log.

~~~bash
run=(taskset -c 0,2,4 python3 -BuS "$D/run.py" --repo "$W/source"
     --bin-dir "$W/candidate/bin" --reference-dir "$W/reference/bin")
proofs=(--step "$W/step.json" --full "$W/full.json")
"${run[@]}" step --out "$W/step.json"
"${run[@]}" full --out "$W/full.json"
"${run[@]}" time "${proofs[@]}" --prompt 32 --steps 32 --repeats 2 --rounds 4 --out "$W/time.json"
"${run[@]}" history "${proofs[@]}" --timing "$W/time.json" --out "$W/history.json"
python3 -BS "$D/audit.py" "${proofs[@]}" --timing "$W/time.json" --history "$W/history.json"
python3 -BS "$D/journal.py" "$W"/{step,full,time,history}.json
~~~

The step checker uses a 32-token prefix and 16 separate single-token steps. The full checker emits scores at every position in chunks of 1, 3, 4, 7, 8, 17, 32, 128 and 256. It checks the [independent b13171 digest](../avx512/gpt-oss-20b-layouts.json). Every scored position has 201,088 finite FP32 outputs. The checker retains input IDs, top choices and SHA-256 digests instead of storing the score matrices. The workload prefixes overlap, so the counts are reported separately.

Both accelerated arms use mapped weights. The candidate must show the AVX-512 row kernel and the two panel markers. During score checks and the separate diagnostic launch, the first worker records the ordered activation sequence for each eligible layer. The gate and up projections each handle four shared inputs. Four distinct down-projection inputs follow. A regular prefix asks only for its final output and therefore crops the last feed-forward layer to a singleton. Subsequent single-token steps each produce 24 layers of events. Timed processes omit per-activation logging.

Timed comparisons use the first 32 full-check input IDs directly. Both servers disable the startup probe, warmup graph, prompt cache, drafting and rollback snapshots. Each fresh server handles an initial request and two identical measured repeats. Greedy generation ignores EOS to keep output counts fixed. All delivered IDs and text digests must agree, and the independent delivery marker stream must match the returned tokens. The history replay uses the same prefix and the first 31 generated IDs. Its post-prompt top choices must equal the remaining 31 delivered IDs. The history checker and diagnostic server must agree on activation coverage.

Setup ends at health readiness. Launch-through-first-reply includes setup and the initial answer. The first-token interval is measured at the local client. The tail ends when the final streaming event arrives. The report averages repeat durations per process and treats process pairs as independent comparisons. First-request costs, response times, process high-water RSS, anonymous memory, disk reads and page faults remain separate. A change in a synthetic expert pass does not establish a change in whole-model performance.
