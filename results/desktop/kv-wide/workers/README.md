# Qwen3 0.6B attention on one, two and four workers

[Results](summary.md) · [Paired ratios](summary.json) · [Source and capture hashes](manifest.json) · [Three-worker control](../README.md) · [Server study](../server/README.md)

This experiment compares the default CPU graph with two-head AVX-512 attention on the same Qwen3 0.6B Q8_0 weights. It uses the [checked pair of inner loops](../native/kvwide.cpp) and the [two-process harness](../probe/direct/README.md). The test forces grouping at both lengths to measure the opportunity on each worker set. Running this harness does not change the server's dispatch rules.

## Replaying the controls

The [derivation](derive.py) changes the existing probe's worker count, affinity, first-arm order, worker metadata and prefix selection. The [link recipe](build.sh) binds the same native kernel object, model libraries and linker wrappers. The default process leaves both grouping settings absent. The candidate enables both. Both load the same mapped GGUF with zero GPU layers, a 4,096-position FP16 cache, 256-token prompt batches and polling disabled.

| Workers | Linux CPU IDs | Mask | First arm at 2,048 | First arm at 3,584 |
| ---: | --- | --- | --- | --- |
| 1 | 0 | 0x1 | A B B A B A A B | B A A B A B B A |
| 2 | 0, 2 | 0x5 | B A B A A B A B | A B A B B A B A |
| 4 | 0, 2, 3, 4 | 0x1d | B A A B A B B A | A B B A B A A B |

A uses the default implementation. B uses grouped AVX-512. Each sequence has four pairs starting with A and four starting with B. The controller and child processes validate their allowed CPUs. The C++ probe also requires a worker pinned to each selected CPU after prefill and after every counted replay. These CPU IDs describe one Linux VM with an AMD EPYC 9V74 and four CPUs of quota. Their performance can depend on the host scheduler.

Only prompt IDs come from the earlier three-worker numerical report. Changing the number of workers can change the partial sums during attention. Each worker count therefore gets **its own default result and independent b13171 replay** for both prefix lengths.

1. The same executable starts in two processes. The controller sends the synthetic directory to both tokenizers and checks the IDs, model geometry and placement. It activates one process at a time.
2. Both processes prefill the same 2,048 IDs. Then each extends the common prefix to 3,584 in whole 256-token chunks. Before the extension, the probe removes the previous continuation and checks the surviving KV interval.
3. At each length the default process saves the last prompt vector and 16 consecutive greedy singleton vectors in an anonymous file. The candidate must match each FP32 byte, the selected token IDs and the full-vocabulary hashes. The default arm must traverse zero grouped rows. The candidate must see 224 key rows and 224 value rows per visible position across all 28 layers.
4. The independent checker replays the same tokens from a fresh context with the same numbers of decode and prompt workers. Both use the matching CPU mask. The checker applies strict per-worker assignment to its prompt pool. The probe requires all 151,936 FP32 values in every continuation row, input IDs and winning IDs to match. Reports keep the hashes of the full checker streams and individual score rows. Comparing original float bytes requires a live replay.
5. Each timed report needs the exact matching proof, generated source, executable and control settings. It repeats both counted warmups before starting clocks and repeats the coverage checks afterward. The second process stays parked while its peer runs and may consume at most one scheduler tick per measured command.

The timer surrounds model graph execution and synchronization on each of 16 singleton steps. Coverage counters and tracing are off during measurements. Each step still has its output checked outside the clock. The paired ratio divides A's total graph time by B's within a pair. Eight repeats of one history do not establish speedups across unseen prompts, other processors, or a complete application.

## Check the archived records without a model

Run the following from this directory in a checkout containing the parent study, using Python 3.11 or newer.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS test_multi.py
python3 -BS test_archive.py
python3 -BS archive.py
~~~

The [archive checker](archive.py) reconstructs the C++ source, verifies the earlier object and executable receipts, checks each report's linkage, mask, order, counters and timing windows, and regenerates the tables and logs. Use `--complete` to require all three checks and three timing reports. Pass `--extract` with a new directory to recover the original JSON and console logs. For historical captures, `--add` accepts the named JSON files with their matching logs. It rejects replacement content and missing proofs.

## Rebuild and replay

The historical build records pin the exact binaries used on this host. The [fresh-build helper](fresh.py) prepares a separate driver copy with local library, checker and wrapper hashes. It retains the checks of the original three-worker record for tokenization. The C++ worker source must still reproduce the exact measured digest. New timings may differ.

Use Linux x86-64 with AVX-512 VNNI, the CPU IDs above available, GCC, GNU-compatible linker wrapping, OpenSSL development headers, Ninja and the [desktop build tools](../../../../DESKTOP.md). Start in a checkout containing these records. The commands create a new export and download the pinned llama.cpp source and model. They never overwrite the historical binaries or reports.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/workers"
base=522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384
work=$(mktemp -d)
git archive "$base" src tests scripts | tar -x -C "$work"
cd "$work"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
test "$(git -C .deps/llama.cpp rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target llama-server --parallel 3
cmake -S src/desktop -B build/upstream -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLMCPU_REFERENCE_ONLY=ON
cmake --build build/upstream --target check-desktop-logits --parallel 3
python3 scripts/fetch_desktop.py qwen3-0.6b
bash "$d/../native/check.sh" build/kvwide65
python3 -BS "$d/fresh.py" prepare
bash results/desktop/kv-wide/workers/build.sh build/kvmulti70
mkdir replays
python3 -BS "$d/fresh.py" commands > replay.sh
source replay.sh
python3 -BS "$d/fresh.py" compare
~~~

The final command audits each new capture and compares its prompt IDs, greedy histories, FP32 score-row hashes, dispatch coverage and independent replay stream with the archived result for the same placement. The command generator includes only the phases present in the archive. The optional `--include-short` control on [multi.py](multi.py) adds a forced 517-token case for independent experiments. Use the same selection for checking and timing. The archive above covers only the two longer prefixes.
