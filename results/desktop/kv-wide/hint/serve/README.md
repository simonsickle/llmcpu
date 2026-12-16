# Qwen3 0.6B KV prefetch on a CPU server

[Results](summary.md) · [Capture hashes](captures.json) · [Native build](../build.json) · [Staged patch](../release.patch.gz)

This experiment asks whether fetching key and value rows ahead of use improves paired AVX-512 attention during long-context decode. It uses the same Linux executable throughout, one active request at a time, and Qwen3 0.6B Q8_0 with FP16 keys and values. No GPU is involved.

## What each run checks

| Arm | LLMCPU_KV512 | LLMCPU_KV512_PREFETCH | Expected AVX-512 trace on eligible input |
| --- | --- | --- | --- |
| plain | unset | unset | Neither marker |
| wide | 1 | unset | Paired |
| hint | 1 | 1 | Paired immediately followed by prefetch |

The score check keeps three server processes resident. Each answers six prompts and two cache replays, delivering 16 greedy token IDs per request. The 2,034-ID prompt rolls back to a 1,792-ID prefix and reaches zero-based position 2,048 on its last output. This is the first point where either paired marker may appear. Forced AVX2 must suppress both markers throughout the run.

Each arm covers 128 vectors of 151,936 FP32 scores, or 19,447,808 values. The controller checks every vector digest, the tokenized input bank, streamed IDs, text and cache work against a prior record for the same CPU placement, instruction setting and weight layout. Three-worker mapped, mapped AVX2 and repacked controls come from the [original server archive](../../server/captures.json). Other configurations require an exact match in the [worker study](../../spread/captures.json).

Only the wide and hint processes participate in timing. For each length of 2,049 and 3,585 IDs, full prefill and one cache replay precede eight measured pairs. Wide runs first in four pairs and hint runs first in four. Each measured request reuses all but its last prompt ID. The primary interval covers 15 decode steps, from the first through the sixteenth complete streamed token. Each ratio divides wide time by hint time. A ratio above one favors prefetch. Logs also report first-token, whole-request, prompt and server generation times.

The controller checks the worker CPU masks, process liveness, request counters, launch flags, non-overlapping streams and exit status. A clean exit or the controller's SIGTERM is accepted after teardown. The inactive process may consume at most one CPU tick per measured request.

## Verify the published records offline

Run from the repository root with Python 3.10 or newer on Linux. No model or compiled server is needed. The fixtures use simulated launch and clock data in memory. The collector verifies the server measurements against the earlier score controls.

~~~sh
study=results/desktop/kv-wide/hint/serve
python3 -BuS "$study/test_hint.py" -v
python3 -BuS "$study/test_collector.py" -v
python3 -BuS "$study/collector.py"
(cd "$study" && sha256sum -c SHA256SUMS)
~~~

The collector invokes the [native verifier](../archive.py), checks the executable and tree, and matches the [23 source digests](../sources.sha256) to the regenerated controller. It checks the exact bytes of each compressed JSON record and transcript, reconstructs the launch and score checks, and recomputes the table. Every timing record must identify the exact score-check JSON by SHA-256.

## Repeat the server runs

Follow the [native build instructions](../README.md). Set `repo` to the patched source export and `binary` to the pinned executable. Place `Qwen3-0.6B-Q8_0.gguf` in `$repo/models/qwen3-0.6b/`. The controller checks the 639,446,688-byte model and its SHA-256 before launching. The archived server SHA-256 is `8ede59bc35b7cf2e7b9bf225af154582b540094c5ac1288fedb6712afa41a199`. A different executable requires its own study.

The worker placements for one through four workers are `0`, `0,2`, `0,2,4` and `0,2,3,4`. All share CPU 0. Reserve these CPUs and run each trial sequentially. The following commands generate and execute the recorded run list using fresh output paths.

~~~sh
set -eu
study=results/desktop/kv-wide/hint/serve
repo=local-runs/index-check/kvhint87
binary=build/kvhint87/llama-server
out=$(mktemp -d)
python3 -BuS "$study/collector.py" --commands >"$out/replay.sh"
. "$out/replay.sh"
python3 -BuS "$study/collector.py" --compare "$out"
~~~

For a separate three-worker mapped check, pass `check --workers 3 --weights mapped` to `hint.py` with `taskset -c 0,2,4` and the same binary, source, server SHA-256 and a fresh `--out`. Add `--avx2` for the fallback check. The timing action requires `--proof` pointing to that build's matching auto check. Use `audit` with the original output options and matching proof to validate a fresh run without launching the server.

## Append a completed record

For a newly measured configuration use the basename `kvhint87-W-L[-avx2]-PHASE` where `W` is the worker count, `L` is `mapped` or `repack` and `PHASE` is `check` or `time`. Keep the original `.json` and `.log` together. The first archive creation requires `--initialize`. Subsequent appends accept new names and reject changes to earlier records. Use `--compare` for repeated runs. For example, when the three-worker mapped score check is new, run the following commands.

~~~sh
python3 -BuS "$study/collector.py" --add "$out/kvhint87-3-mapped-check.json"
python3 -BuS "$study/collector.py" --require 3-mapped-check
~~~
