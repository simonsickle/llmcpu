# Indexing special tokens in a byte-pair vocabulary

[Results](summary.md) · [Launch manifest](launch.sha256) · [Build](build.json) · [Code changes](release.patch.gz) · [Statistics and digests](captures.json)

The pinned llama.cpp loader scans its token map four times to detect special tokens, mark unused controls, find end-of-generation tokens and adjust a few GPT-OSS attributes. On Qwen the map holds more than 150,000 entries. Only a small fraction of those entries can affect these passes.

The [candidate](patch.py) scans the map once and remembers pointers to every control token and every token whose first byte could match a literal in those four passes. The same predicates then run over that list in the map’s original order. Order matters because several aliases can identify a single special token and the first match wins. CMake checks the upstream source digest for the four passes before changing their input range.

The index is eligible on the fast byte-pair encoding (BPE) path for maps with at least 65,536 entries. The original traversal remains available for other tokenizers, disabled settings, allocation failure or more than 16,384 candidates. In the measured build, `LLMCPU_SPECIAL_INDEX=0` disables the index. An unset option or `LLMCPU_SPECIAL_INDEX=1` allows it.

## What the checks cover

The [native test](native.cpp) runs the four original passes with and without the candidate list. It compares token attributes, special IDs, end-of-generation sets and diagnostic messages. Fixtures exercise all 69 literal strings, different insertion orders, metadata taking precedence, ordinary text marked as a control, unusual bytes, thresholds and bypass settings. The [transcript](native.log) covers an optimized build, a second build with AddressSanitizer and UndefinedBehaviorSanitizer, and CMake checks for LF, CRLF and a changed predicate.

The [driver](index.py) uses [check-desktop-logits](../../../../tests/desktop_logits.cpp) with `--vocab` on five pinned GGUFs. It reuses the [earlier vocabulary protocol](../pieces/README.md). In the raw records, `direct` means the index was explicitly requested during launch or eligible in a model summary. The diagnostic exercises five settings on every model.

| Setting | Vocabulary path |
| --- | --- |
| `stock` | Stock implementation |
| `disabled` | Vocabulary bypass even with the index requested |
| `plain` | Existing fast vocabulary path with the index disabled |
| `direct` | Explicit request for the index |
| `auto` | Candidate default |

The three Qwen vocabularies must show the index marker before parallel BPE loading for the last two settings. Granite and SmolLM2 are below the size threshold and serve as controls.

Each stream contains a 20-byte header with format, token count, merge count and measured loading time. After that come token text, decoded pieces, attributes, FP32 scores and ranked merges. For each model every launch must agree with the [published stock payload](../pieces/captures.json) on counts, byte length and SHA-256. This catches even a change shared by all five settings. The payload excludes the special-ID table and end-of-generation set, which the native fixtures compare separately. The load clock is outside the payload. The archive stores digests and metadata and does not include model or vocabulary bytes.

## What is timed

The **vocabulary** clock covers vocabulary-only loading, including model metadata. It ends before the checker enumerates the vocabulary. The **checker** clock covers process launch through exit, including serialization and pipe transfer. GGUF hashing and payload verification take place outside both clocks. Generation and the wait for the first chat token fall outside this experiment.

Timing requires the successful diagnostic with the same executable and source. Each sample starts a fresh process with tracing disabled. The trial compares A (`plain`) with B (`auto`) in 16 pairs per model. The order AB, BA, BA, AB repeats four times. Both settings use `LLMCPU_STOCK=0` and the Linux CPU set 0, 2 and 4. Checking file hashes before launching can warm the file cache. The two smaller vocabularies show how much timing can vary with the same active code.

## Verify without models

Run on Linux with Python 3.11 or newer from the repository root. The [collector](collect.py) verifies each transcript, rechecks the controls and recalculates ratios from paired clocks. It shares the [vocabulary build check](../pieces/build.py), [paired clock arithmetic](../pieces/collect.py) and [archive writer](../../batching/prefix-blocks/dense/partial/collect.py) to verify the summaries and file digests. Add `--complete` to require both phases. With the original Git history, `--history` verifies the [358 source files](parent.sha256) at the [parent revision](base.txt) and checks that the archived patch and a separately generated patch produce the same two files.

~~~bash
set -euo pipefail
d=results/desktop/checks/special
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_index.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp` and the five model packages in the [shared driver](../pieces/pieces.py). Fetch missing packages with [fetch_desktop.py](../../../../scripts/fetch_desktop.py). Use an otherwise idle machine with the logical CPUs above and an executable temporary directory. These checks use GCC, Ninja, AddressSanitizer and UndefinedBehaviorSanitizer. The binary hash can change with the build path and compiler. Keep a fresh launch manifest with the new records.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/checks/special"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 check-desktop-logits llama-server
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{parent,source,before,after}.sha256 "$w/"
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
python3 -BS "$d/build.py" --files "$w" --source "$s" >"$w/build.json"
checker=$(sha256sum "$s/build/linux/bin/check-desktop-logits" | cut -c1-64)
for mode in prepare preflight; do
    python3 -BS "$d/index.py" "$mode" --source "$s" --server-sha "$checker" --pins "$w/launch.sha256"
done
args=()
for mode in check time; do
    f="$w/index194-$mode"
    taskset -c 0,2,4 python3 -BuS "$d/index.py" "$mode" --source "$s" --pins "$w/launch.sha256" \
        --out "$f.json" "${args[@]}" >"$f.log" 2>&1
    python3 -BS "$d/index.py" audit --pins "$w/launch.sha256" --out "$f.json" "${args[@]}" | cmp - "$f.log"
    args=(--proof "$f.json")
done
~~~
