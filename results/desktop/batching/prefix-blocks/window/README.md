# An eight-request CPU prefix window

[Score checks](scores/summary.md) · [Command results](commands/summary.md) · [Measured edit](00-window.patch.gz) · [Parent release](../release/README.md)

The experimental `--prefix-window 8` option grouped requests about the same document while returning answers in input order. Across eight interleaved questions it reused **5,120 prompt tokens** on each model. Processing those questions in input order reused 768. Both schedules matched fresh evaluation on all 64 generated IDs, eight response texts and every full-vocabulary score digest per model.

| Mapped model | Prompt tokens | Evaluated in input order | Evaluated with window | FP32 values compared per policy |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B Q8_0 | 8,708 | 7,940 | 3,588 | 9,723,904 |
| Granite 3.0 1B A400M Q4_K_M | 9,606 | 8,838 | 4,486 | 3,145,920 |

The [three fictional directories](scores/questions.py) share some initial sections. The client issues the first request immediately and keeps the final request fixed to preserve reuse across window boundaries. It reorders the middle six and buffers answers until the earlier lines are ready. This can delay early rows. Here it reached the [fixed-endpoint upper bound](scores/README.md#independent-optimality-check) on both tokenizers.

These are pre-release measurements on one AVX-512 VNNI Linux VM. The fixed-output score runs measure cache credit. The [separate CLI checks](commands/README.md) use natural stops and verify byte-identical JSON Lines output. Only completed timed comparisons in the command results provide latency measurements. One compatibility pair contributes no timings.

## Verify offline

Run from the repository root with Python 3.11 or later. The optional `--history` check reads the two public Git revisions and reconstructs the exact staged server tree in memory. Omit that flag in a source export without Git history.

~~~bash
d=results/desktop/batching/prefix-blocks/window
python3 -BS "$d/verify.py" --history
python3 -BS "$d/test_verify.py"
python3 -BS "$d/scores/archive.py" --complete
python3 -BS "$d/commands/archive.py"
python3 -BS "$d/commands/test_archive.py"
python3 -BS "$d/commands/test_window.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

[The source manifest](source.json) pins the original [release inputs](../release/sources.json), [build receipts](receipts/), score drivers and command drivers. The release tree is the six source edits from `25e0f88` applied to `567c6bc`. The later window edit changes only `scripts/batch_prompts.py` and adds `tests/test_prefix_window.py`. The [verifier](verify.py) reconstructs those two files from the preserved parent client and original patch. The CLI collector separately verifies each command report against [its manifest](commands/manifest.json) as captures arrive.

## Rebuild the measured client

Use the [Linux build dependencies](../../../../../DESKTOP.md#linux-x86-64), GCC 14.2, Ninja and a machine with AVX-512 VNNI and guest CPU IDs 0, 2 and 4 available. Start in the repository root. The following creates a private export, keeping the current checkout unchanged.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/window"
work=$(mktemp -d)
source="$work/source"
scores="$d/scores"
commands="$d/commands"
mkdir "$source"
git archive 567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a \
    scripts src/desktop tests | tar -x -C "$source"
git archive 25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178 \
    scripts/batch_prompts.py scripts/local.py src/desktop/CMakeLists.txt \
    src/desktop/prefix_blocks.cmake src/desktop/prefix_blocks.hpp tests/test_prefix_blocks.py \
    | tar -x -C "$source"
python3 -BS "$d/verify.py" --parent "$source"
gzip -dc "$d/00-window.patch.gz" | patch -d "$source" -p1
ln -s "$PWD/results" "$source/results"
python3 -BS "$d/verify.py" --client "$source"
python3 -BS "$scores/archive.py" --repo "$source" --complete
WINDOW_TEST_REPO="$source" python3 -BS "$scores/test_scores.py"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git "$source/.deps/llama.cpp"
test "$(git -C "$source/.deps/llama.cpp" rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
cmake -S "$source/src/desktop" -B "$source/build/linux" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF
cmake --build "$source/build/linux" --target llama-server --parallel 3
binary="$source/build/linux/bin/llama-server"
server_sha=$(sha256sum "$binary" | cut -d' ' -f1)
for model in qwen3-0.6b granite-moe
do
    python3 "$source/scripts/fetch_desktop.py" "$model"
done
~~~

The symlink lets both drivers read the same public staff fixture. Use the same shell for the [score replay](scores/README.md#fresh-replay) and [CLI replay](commands/README.md#repeat-the-commands). A rebuilt executable may have a different SHA-256. Keep all replays under fresh paths.
