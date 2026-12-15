# Replaying prefix reuse on the Linux release builds

The [timed server](../README.md) and these servers came from separate build directories. All three used the same six source edits recorded in [sources.json](../sources.json). The two additional builds use the ordinary Linux desktop build script and its AVX2 test configuration. The [manifest](manifest.json) records both executable digests, hashes for each original JSON and its reference, compressed-file digests and console logs.

Each model has two scoring replays. The regular server uses AVX-512 VNNI. The AVX2 test server traps entry to the VNNI assembly and the client disables VNNI and AVX-512. Each replay checks eight prompts and 64 forced output tokens per policy. The auditor compares every input and output ID, text digest, full FP32 row digest, prefix trace, and number of cached and processed prompt tokens with the original study in the same mode. The automatic cache is a control. It must reproduce its original differences.

| Model | Scores per policy on each build | Blocks vs fresh changed rows | Automatic vs fresh changed IDs |
| --- | ---: | ---: | ---: |
| Qwen3 0.6B | 9,723,904 | 0 | 0 |
| Granite 1B A400M | 3,145,920 | 0 | 22 |

The ordinary build also ran the actual recompute and reuse commands with four chat inputs per model. The output bytes, including natural stops and lengths, matched the [command study](../commands/README.md). Qwen3 delivered 25 tokens and Granite delivered 22. These replays measure correctness. Other compilation and test work was allowed on the host during the checks. The clocks in these records are excluded from all performance claims.

An environment restart interrupted the first AVX2 run during fresh prefill. After rechecking both executable hashes, we retained the completed command and AVX-512 recordings and ran both AVX2 cases from the beginning. Only complete recordings appear here.

## Check without models

From the repository root, with Python 3.11 or later, run the following commands. They verify the full [original study](../summary.md) as well as the independent rebuild and negative tests. The stored digests allow exact comparisons. To observe the kernels and recompute the scores, use a fresh replay.

~~~sh
p=results/desktop/batching/prefix-blocks/release
python3 -BS "$p/verify.py" --complete
python3 -BS "$p/commands/archive.py"
python3 -BS "$p/rebuild/check.py"
python3 -BS "$p/rebuild/test_rebuild.py"
~~~

## Repeat on Linux x86-64

Use the release that introduced `src/desktop/prefix_blocks.cmake`, GCC 14.2, AVX-512 VNNI and CPUs 0, 2 and 4. Use a separate fresh source directory so the commands exercise the two Linux binaries. Both source checks and the CLI comparisons require the recorded versions of the scripts. New executable digests may differ. Place the pinned GGUFs under `models`, or use the fetch commands below.

~~~bash
set -euo pipefail
release=$(git log -1 --format=%H --diff-filter=A -- src/desktop/prefix_blocks.cmake)
test -n "$release"
work=$(mktemp -d)
mkdir "$work/source"
git archive "$release" | tar -x -C "$work/source"
cd "$work/source"
export JOBS=3 OPENBLAS_NUM_THREADS=1
bash scripts/build_desktop.sh
bash scripts/build_desktop.sh --offline --test-avx2
python3 scripts/fetch_desktop.py qwen3-0.6b
python3 scripts/fetch_desktop.py granite-moe
d=results/desktop/batching/prefix-blocks/release/rebuild
bash "$d/run.sh" "$work/replay"
python3 -BS "$d/check.py" --fresh "$work/replay"
~~~

The runner requires a new directory and checks the two server hashes before and after each job. It leaves all six JSON files and adjacent logs there. The separate `--archive` operation imports verified recordings into an empty study and refuses to replace the existing archive.
