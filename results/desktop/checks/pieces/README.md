# Loading a BPE vocabulary without decoding the same token twice

[Results](summary.md) · [Launch manifest](launch.sha256) · [Build](build.json) · [Code changes](release.patch.gz) · [Statistics and digests](captures.json)

The CPU runtime builds a table of decoded token pieces when loading a model. For ordinary byte-pair encoding (BPE), the original path constructs a vector of Unicode code points, converts it to bytes and copies those bytes to the caller. A long piece can outgrow the first output buffer and require a second decode.

The [candidate](patch.py) inverts the pinned tokenizer’s own 256 byte encodings once. Existing workers share that read-only table and decode matching tokens directly into strings. It uses the parallel BPE path for vocabularies with at least 65,536 tokens. The fast path requires normal token attributes and skips whitespace-escaping and Soprano tokenizers. Unknown or malformed byte symbols send the whole token to the original decoder.

## What the checks cover

The [native test](pieces.cpp) checks all one- and two-byte raw inputs, all one- and two-byte values encoded with the pinned Unicode helper, long strings, guard pages and fallback controls. Its [log](native.log) covers an optimized probe and a second probe compiled with AddressSanitizer and UndefinedBehaviorSanitizer. The linked llama.cpp libraries keep their release flags.

The [driver](pieces.py) runs [check-desktop-logits](../../../../tests/desktop_logits.cpp) with `--vocab` for five pinned GGUF files. It compares the stock path, the explicit vocabulary bypass, the existing parallel decoder, forced direct decoding and the candidate default. The Qwen models exercise direct decoding. Granite and SmolLM2 stay below the size threshold in all five settings. The diagnostic needs the corresponding dispatch markers for each case.

The checker emits a 20-byte header with a format identifier, token count, merge count and measured load time. The driver parses every field of each stock payload. It requires the counts, payload length and SHA-256 digest to agree across all launches of the same model. The payload covers each token’s original text, decoded piece, attributes and FP32 score, followed by all ranked merges. The archive contains the recorded metadata and digests. It does not redistribute the model or vocabulary bytes.

## Clocks and controls

The **vocabulary** clock inside the checker covers vocabulary-only model loading, including metadata. It ends before the checker enumerates the vocabulary. The **checker** clock runs from process launch through exit, including serialization and pipe transfer. File hashing and payload verification run outside both clocks. These are startup measurements. They do not measure generation throughput or the time to first text in a chat.

Each timing requires a successful diagnostic. The timing run omits tracing and starts a new process for every sample. A sets `LLMCPU_BYTE_PIECES=0` to use the previous implementation. B leaves that variable unset. Both set `LLMCPU_STOCK=0`. Each model runs 16 paired comparisons in AB, BA, BA, AB order repeated four times. The Linux CPU set is 0, 2 and 4. Hashing each GGUF before the run can warm the file cache. The two smaller models help show how much the clock varies with the same active code.

## Verify without models

Run on Linux with Python 3.11 or newer from the repository root. The [collector](collect.py) verifies each transcript, rechecks the controls and recalculates ratios from paired clocks. It uses the [shared archive writer](../../batching/prefix-blocks/dense/partial/collect.py) to verify the summaries and file digests. Add `--complete` to require both phases. With the original Git history, `--history` verifies the [357 source files](parent.sha256) at the [parent revision](base.txt) and checks that the archived patch and a separately generated patch produce the same two files.

~~~bash
set -euo pipefail
d=results/desktop/checks/pieces
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_pieces.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 at `.deps/llama.cpp` and the five model packages in [the driver](pieces.py). Fetch missing packages with [fetch_desktop.py](../../../../scripts/fetch_desktop.py). Use an otherwise idle machine with the logical CPUs above and an executable temporary directory. These checks use GCC, Ninja, AddressSanitizer and UndefinedBehaviorSanitizer. The binary hash can change with the build path and compiler. Keep a fresh launch manifest with the new records.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/checks/pieces"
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
    python3 -BS "$d/pieces.py" "$mode" --source "$s" --server-sha "$checker" --pins "$w/launch.sha256"
done
args=()
for mode in check time; do
    f="$w/pieces171-$mode"
    taskset -c 0,2,4 python3 -BuS "$d/pieces.py" "$mode" --source "$s" --pins "$w/launch.sha256" \
        --out "$f.json" "${args[@]}" >"$f.log" 2>&1
    python3 -BS "$d/pieces.py" audit --pins "$w/launch.sha256" --out "$f.json" "${args[@]}" | cmp - "$f.log"
    args=(--proof "$f.json")
done
~~~
