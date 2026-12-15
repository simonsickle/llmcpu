# Default attention versus grouped AVX-512

This second comparison measures a change in both grouping and vector width. The [single-process study](../README.md) isolates the width of the two-head kernels. The ordinary runtime reads its grouping switch once per process, so a clean default comparison needs distinct resident processes.

The [controller](control.py) starts two copies of the same executable, using the same model file, prompt, worker mask, cache types and context. A leaves both `LLMCPU_GROUPED_KV` and `LLMCPU_KV512` unset. B enables both. Each pool uses three pinned workers with polling disabled. Each process waits for a one-byte command on its private pipe before proceeding.

| Command | Evidence |
| --- | --- |
| P | Build the next prefix in aligned chunks and check its last logits and token against the primary proof |
| W | Run counted singleton steps with the default process first, then the candidate |
| D | Return all seventeen full-vocabulary score hashes per process, including the final prefill output |
| T | Execute a single sixteen-step timed arm and rewind only the appended KV positions |
| E | Repeat counted coverage with the candidate first |
| Q | Free the context and exit after both processes have completed the final trial |

Only one process receives a command at a time. The default process writes seventeen FP32 vocabulary vectors to a shared anonymous in-memory file after the first counted replay. The candidate reads and compares them before any timed trials. Each later graph checks every output byte against those vectors. The harness also requires the exact earlier primary score and token history.

The score check requires the production grouped-KV marker once in B and never in A. It counts zero grouped rows in A and the exact number of visible keys and values in B. Both processes must reproduce this coverage before and after the timed set. During timed trials all production tracing and per-row counters are off. Each arm's monotonic clock interval must fit inside the controller's command interval. Intersecting intervals and inconsistent per-graph clocks fail the run. The parked process may accrue at most one Linux scheduler tick over any measured command.

These checks address graph execution under one host's placement. A separate process retains its own context and pool, while the OS can share mapped weight pages. They do not measure server startup, prompt processing or the cost of maintaining two user-facing sessions.

## Reproduce

Start in the repository root. Set `study` to this directory, `wide` to the checked kernel source, `primary` to the original successful three-process [numerical proof](../run.py) and `out` to a new path.

~~~bash
set -euo pipefail
bash "$study/build.sh" "$out" "$wide"
model=qwen3-0.6b
taskset -c 0,2,4 python3 -BuS "$study/control.py" check "$model" --primary "$primary" --work "$out" --out "$out/check.json"
taskset -c 0,2,4 python3 -BuS "$study/control.py" time "$model" --primary "$primary" --proof "$out/check.json" --work "$out" --out "$out/time.json"
python3 -BS "$study/control.py" audit "$out/check.json" --primary "$primary"
python3 -BS "$study/control.py" audit "$out/time.json" --primary "$primary" --proof "$out/check.json"
python3 -BS "$study/test_control.py"
~~~

Use `--prefix 517`, `--prefix 2048` or `--prefix 3584` on the check command to choose one length already covered by the primary proof. The timing command inherits the chosen length. Each reported ratio is the sum of sixteen default graph times divided by the sum of the corresponding candidate times within a pair. The median includes eight pairs in first-arm order A, B, B, A, B, A, A, B.
