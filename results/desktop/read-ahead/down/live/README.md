# GPT-OSS layer-reader diagnostics

[Submission clocks](summary.md) · [Raw captures](raw/) · [Build inputs](build.json) · [Native fixture and overlay](../README.md)

The Linux layer reader checks which pages are present and requests missing ranges before computing the selected expert products. This diagnostic asks how much time worker zero spends doing that for the **down projection**, the last matrix needed for the feed-forward output.

The baseline observes the ordinary, synchronous order. The first clock covers both the gate and up submissions. The second covers down submission, including the page-residency calls. Each clock sums elapsed times across eligible layers of that graph. Other projection and model work, startup, and requests inside a separate server process are outside these sums.

The code question spent 963.103 ms in down submission on its first graph and 1.362 ms in the same section on the repeated prompt. The short question spent 111.794 ms there on the first graph. The one-token control qualified for no split. These are single diagnostic observations. The time spent on page advice cannot tell us how much can overlap with computation. The early request may also disturb other reads.

## Scope of each capture

- The [baseline](source/diagnose.py) uses the synchronous observer only. A comparison adds the ordinary reader with no instrumentation and the candidate with the down submission moved after the existing barrier. The ordinary reader has no clock row. On a split, worker zero still owns its original first strip. Deferred work must complete on that worker before that strip.
- Each server process uses the mapped GPT-OSS 20B GGUF, three CPU threads on Linux CPUs 0, 2 and 4, a 2,048-token context, and a fixed length of eight output IDs for each of two uncached requests. The repeat reuses the running process and whatever file pages the OS retained. All three questions are from the earlier [layer study](../../../read-ahead.md). The controller checks their input and output hashes and logical expert bytes against that study. It records server-attributed reads and faults separately.
- The two possible score checks use the same build's desktop checker, then compare all input IDs, winners and FP32 score bytes by SHA-256 against the original mapped controls. The full case has 456 positions and the decode control has 16 singleton steps. Only the cases listed in [the manifest](manifest.json) have been archived. A singleton control cannot exercise the deferred path.
- Each cold process starts only after the existing reader verifies ownership and the GGUF digest, takes the file lock, requests eviction on that file alone and verifies zero resident pages. Hashing a retained-cache control can warm its pages. These trials do not emulate a particular RAM limit.

## Check the evidence

Use Python 3.11 or newer from the repository root. No weights are needed. The history option restores the pinned helper programs and earlier references to temporary storage and checks the [original Git tree](../raw/tree). It needs a complete SHA-256 Git checkout with [the baseline revision](https://github.com/simonsickle/llmcpu/commit/3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474).

~~~bash
d=results/desktop/read-ahead/down/live
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py" --history --complete
python3 -BS "$d/test_archive.py" --history
~~~

The verifier checks the author and staged patches, the [historical build sequence](receipts/priority-build.log), per-step outputs, executable receipts, launcher hashes, controller identity and event order. It reconstructs the exact console log for each compressed JSON. Add `--bin-dir` with the directory of the original checker and server to compare their bytes. A fresh build can have different hashes. The [historical shell file](receipts/stage.sh) documents the private incremental build and needs the original scratch directories.

## Collect fresh diagnostics

Build the [candidate](../candidate.patch.gz) on the baseline source revision with the repository's pinned Linux desktop build. Use the bundled version of llama.cpp, Release mode, and the normal CPU server and checker in `build/linux/bin`. The candidate root must include the original scripts, the benchmark references in `results` and the verified GPT-OSS GGUF in `models/gpt-oss-20b`. Use a separate output directory for fresh trials.

~~~bash
set -eu
: "${repo:?Use the root of the candidate build}"
work=$(mktemp -d)
python3 -BS "$d/archive.py" --history --source "$repo" --prepare "$work/driver"
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
run=(taskset -c 0,2,4 python3 -BuS "$work/driver/diagnose.py")
"${run[@]}" baseline --repo "$repo" --binary-sha "$sha" --prompt code \
    --out "$work/retained.json" >"$work/retained.log"
python3 -BS "$work/driver/diagnose.py" audit --repo "$repo" --out "$work/retained.json"
~~~

For the cold setting only, close other GGUF users first and include `--drop-gguf` with a new output path. Repeat with `--prompt short` or `--prompt tiny`. The comparison uses `compare` in place of `baseline`. The checker uses `full` or `decode` with the SHA-256 of `check-desktop-logits` instead. The audit uses the original script pins and local build identity. The archived records remain bound to their original executables.
