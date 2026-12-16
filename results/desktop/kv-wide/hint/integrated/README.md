# Combined CPU launcher and attention build

[Checks](summary.md) · [Native build log](native/build.log.gz) · [Source hashes](release.sha256) · [Executable hashes](binaries.sha256)

This build combines the [corrected launcher](../../../batching/rebuild89/README.md), [paired AVX-512 and prefetch switches](../README.md) and [AVX2-only build fix](../../../avx512/fallback/restricted/README.md). The normal Linux server was built from scratch with GCC 14.2, one build job and llama.cpp b13171. The standalone candidate timings in [the worker study](../../spread/summary.md) and [prefetch study](../serve/summary.md) each identify their own server. This page covers correctness on the integrated executable.

## What the checks establish

The [kernel suite](native/build.log.gz) ran with ordinary and stock dispatch. Three further runs used [paired attention](native/wide.log.gz), [both switches](native/hinted.log.gz) and [both with AVX-512 and VNNI disabled](native/fallback.log.gz). Each run covered 180 paired worker chunks and 60 layout checks. The [separate linked guard](native/guard.json.gz) used fresh processes for 18 selector combinations, including mismatched key and value strides.

The [command checker](cli.py) uses a public input and an expected output digest from [the launcher archive](../../../batching/rebuild83/README.md), [eight-slot correction](../../../batching/rebuild85/README.md) or [short-tail correction](../../../batching/rebuild89/README.md). Each command runs with a clean environment and temporary home directory. The checker observes the launcher's own Linux child and verifies the executable, mapped or repacked GGUF, argument list and CPU affinity. Only the temporary port is normalized. The comparison removes four log arguments used by the earlier observer. A passing command exited cleanly, wrote no diagnostics and matched the exact JSON Lines output digest. These command checks do not sample model scores.

The [streaming checker](live.py) runs the [same eight requests per arm](../serve/README.md) on the normal bundled executable via `scripts/local.py`. It checks the actual flags and dispatch controls at launch. The benchmark launcher defaults to no cache reuse, and the requests set their own cache policy. The checker verifies the number of prompt IDs recomputed and reused, generated IDs, full-vocabulary FP32 digests, trace positions and clean teardown across three cases. They are ordinary attention, paired AVX-512, and paired AVX-512 with prefetch. The automatic run uses the earlier [three-arm control](../serve/summary.md). The forced AVX2 run uses the [restricted server control](../../server/summary.md). Compare a setting against its own control. The model can produce different results under different CPU instruction sets or weight layouts.

The first three attempts to observe the CLI were rejected. This Linux guest does not provide the optional per-task `children` file in procfs. The [original logs](rejected/) contain no accepted outputs. The revised checker starts each command in a private session, finds members of its process group and confirms the parent, process group and session IDs before reading the direct child's command line. The successful reruns kept the original input, executable and output checks.

## Verify without running a model

Use Python 3.11 or newer on Linux. The verifier rechecks the native evidence, reconstructs each expected command receipt and replays each score record. Verifying a saved record does not run inference. The optional `--complete` flag also requires all eight commands and both score profiles.

~~~bash
d=results/desktop/kv-wide/hint/integrated
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS "$d/test_cli.py"
~~~

## Rebuild and rerun

Use a full SHA-256 checkout with the [Linux desktop dependencies](../../../../../DESKTOP.md#linux-x86-64), GNU patch and the local b13171 checkout. Activate `.venv` if it contains CMake and Ninja. Run the following from the repository root. Use a Linux AVX-512 VNNI host with logical CPUs 0, 2 and 4 available. The checks require the original GGUFs for Qwen3 0.6B, Granite MoE and GPT-OSS 20B.

~~~bash
set -euo pipefail
d=results/desktop/kv-wide/hint/integrated
work=$(mktemp -d)/build
bash "$d/rebuild.sh" "$work" --build
export LLMCPU_TEST_REPO="$work/src" LLMCPU_TEST_BUILD="$work"
ln -s "$PWD/models" "$work/src/models"
sha=$(awk '$2=="bin/llama-server" {print $1}' "$work/binaries.sha256")
python3 -BS "$d/cli.py" list
for label in q3-fresh q3-window q3-fields q3-eight granite-eight oss-final q3-window-avx2 q3-4096
do
    python3 -BS "$d/cli.py" list | grep -q "^AVAILABLE $label " || continue
    args=("$label" --server-sha "$sha" --out "$work/$label.json")
    taskset -c 0,2,4 python3 -BuS "$d/cli.py" run "${args[@]}"
    python3 -BS "$d/cli.py" check "${args[@]}"
done
for mode in auto avx2
do
    args=(--repo "$work/src" --server-sha "$sha" --out "$work/$mode.json")
    if [[ $mode == avx2 ]]; then args+=(--avx2); fi
    taskset -c 0,2,4 python3 -BuS "$d/live.py" check "${args[@]}"
    python3 -BS "$d/live.py" audit "${args[@]}"
done
~~~

Omit `--build` to reconstruct all 343 source and support files plus the example and check their aggregate digest. The [tree](tree) identifies the original staging snapshot. New file paths and compilers can change binary hashes. The live checks accept a new binary digest explicitly and keep the archived reference data fixed. Run only the command labels marked available by `list`.
