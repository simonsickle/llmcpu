# AVX-512 cache traversal in Qwen3 0.6B

[Results](summary.md) · [Build and record digests](manifest.json) · [Synthetic comparison](../stride/README.md)

This Linux experiment runs the three attention policies from the [native comparison](../stride/native/tiles.inc) inside the same Qwen3 0.6B Q8_0 model. All three use the released AVX-512 score and value kernels. The comparison asks whether reducing repeated mask work and changing the traversal order help after including the rest of the model’s single-token graph.

| Arm | Worker traversal |
| --- | --- |
| Original | Run the existing AVX-512 grouped helper in head-pair order |
| Heads | Check for a dense mask once and finish one head pair before advancing to the next |
| Blocks | Use the same dense-mask procedure and finish all eight head pairs for each 48-row block |

The [adapter](bridge.cpp) wraps the external flash-attention entry point for single-token calls in the test program. It delegates prompt processing to the ordinary operator. It checks the production AVX-512 shape gate and restricts the replay to 16 query heads, eight KV heads, 128 coordinates, 2,048-byte FP16 key and value row strides and three workers. A visible key after the first 2,048 is required. Both experimental choices require positive zero for each visible mask entry and negative infinity for padding. A declined or incomplete call invalidates the capture. A worker with an unsupported chunk fills the original partial range before joining its peers.

All arms retain the same worker boundaries, output layout and b13171 partial reducer. The [generator](generate.py) verifies the original reducer against the pinned local build. It derives the driver from the [single-process replay](../quad/generate.py) and uses the [native helper generator](../stride/native/prepare.py). The application server has its own dispatch rules. This binary leaves the ordinary grouped F16C selector unset.

## Score and timing checks

The [controller](measure.py) checks CPU placement, layer and head counts, model bytes and mapped Q8_0 dispatch. Each arm starts with the same prefilled input. The test replays 16 greedy continuation steps at 2,048 and 3,584 prompt tokens. It compares full FP32 vocabulary rows in memory, requires finite values and checks the selected tokens. The initial comparison also streams all reference rows to a private memory file and compares every row digest and prompt ID to the [published Qwen3 check](../raw/kvbench65-check-qwen3-0.6b.json.gz). That earlier check provides the independent b13171 continuation replay.

Each audited step must account for 28 layers × three workers, eight head pairs × every visible row per layer and 16 partial vectors of 130 floats per worker and layer. These counters measure successfully returned chunks and their inferred coverage. The native build also reruns the 74,880-value synthetic guard in the same object and checks extra shape, layout and disabled-switch controls.

Timing requires the matching score file and build seal. Each length starts and ends with counted replays of all arms. The controller turns off tracing and coverage counters during the twelve timed triplets. Each permutation occurs twice. Each relative order occurs six times. The clocks cover model execution and synchronization. The program checks all logits after each timed step, outside the measured interval. It omits startup, prefill, sampling, rewinding and model loading. Repeated timings share one model context and token history.

## Timing harness correction

The [first score run](raw/kvstride80-check.json.gz) passed. The original timing wrapper then tried to compare raw proof bytes with a JSON encoder and exited before writing the timing report. No intervals from that attempt enter the results. The revised [driver](measure.py) compares bytes directly. It rejects a changed file even if parsing would yield an identical JSON object.

We rebuilt the experiment and repeated its full score check before timing. The [archive checker](archive.py) verifies the original [transcript](raw/kvstride80-check.log), checks the two score histories for equality and requires the timing report to reference the new proof and build. The C++ driver and kernels are unchanged.

## Offline verification

Run from this folder in the repository with Python 3.11 or newer. These checks use the original score proof, source hashes and stored build metadata. They do not load models.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS test_measure.py
python3 -BS archive.py
~~~

Use `--complete` to require both score and timing records. The [archive](archive.py) recomputes the schedules, statistics, summary files, output logs and each digest link. It checks the driver bytes and build seal. Supplying the original `--work` also verifies the compiled files. For append-only collection, use `--seal HASH --work DIR --add PATH` with the original JSON and same-stem log. Accepted names are `kvstride84-check.json` and `kvstride84-time.json`.

## Replay with the original build inputs

Run at the repository root on a Linux x86-64 AVX-512 VNNI host with CPUs 0, 2 and 4 available. The [inputs](inputs.sha256) pin the released KV sources and the b13171 headers and operator used for the original build. The [static archives](../probe/static.sha256) are the ones used by the earlier model probe. Changes to these inputs require an independent study. The CPU binary needs GCC, GNU binutils, Python 3.11+, OpenSSL development headers, an executable scratch filesystem and the pinned mapped Qwen3 weights. The commands below create separate outputs. Close any other model readers before starting.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/traversal
out=$(mktemp -d /dev/shm/kv-traversal.XXXXXXXX)
work="$out/build"
taskset -c 1 bash "$d/build.sh" "$work"
seal=$(sha256sum "$work/seal.sha256" | cut -d' ' -f1)
runner=(taskset -c 0,2,4 python3 -BuS "$d/measure.py")
flags=(--work "$work" --seal "$seal")
proof="$out/kvstride84-check"
clock="$out/kvstride84-time"
"${runner[@]}" check "${flags[@]}" --out "$proof.json" >"$proof.log" 2>&1
"${runner[@]}" time "${flags[@]}" --proof "$proof.json" --out "$clock.json" >"$clock.log" 2>&1
python3 -BS "$d/measure.py" audit --seal "$seal" --out "$proof.json" | cmp - "$proof.log"
python3 -BS "$d/measure.py" audit --seal "$seal" --proof "$proof.json" --out "$clock.json" | cmp - "$clock.log"
~~~
