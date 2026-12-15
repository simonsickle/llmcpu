# Shared documents beyond 2,048 tokens

[Request results](requests/summary.md) · [Score protocol](requests/README.md) · [Measured patch](long.patch.gz) · [Build record](build.json)

This experiment extends the [one-slot CPU policy](../release/README.md) to longer prompts. One mapped model retains the preceding prompt. A question at the end of a shared document can start from an earlier complete 256-token block. Reusing computation requires the same input IDs, physical position and prompt chunking. The policy always evaluates the last prompt token and excludes tokens generated in the previous answer.

The first 4,096-token Granite trial used three questions with 3,186, 3,187 and 3,186 prompt IDs. The two follow-ups each reused 3,072. This cut evaluated prompt tokens from **9,559 to 3,415** across the three questions. With six additional boundary checks, the fresh, recompute and reuse launches agreed on all 72 generated IDs and 3,539,160 FP32 vocabulary scores per launch. The last control used 4,086 input tokens, eight generated tokens and two spare positions.

On Qwen3 0.6B the same three questions had 2,854, 2,854 and 2,853 prompt IDs. The two follow-ups each reused 2,816. This reduced the total evaluated prompt tokens from **8,561 to 2,929**. All three modes agreed on 72 generated IDs, nine answer texts and 10,939,392 FP32 vocabulary scores per launch.

## Limits of the patch

| Mapped CPU model | Default context | Additional settings in this experiment |
| --- | ---: | --- |
| Granite 3.0 1B A400M Q4_K_M | 2,048 | 4,096 |
| Qwen3 0.6B Q8_0 | 2,048 | 4,096 and 8,192 |

The launcher sets a single slot, a logical batch equal to the requested context and a microbatch of 256. Independent parallel queues retain their original sizes. The server checks the actual per-sequence context against both the requested size and the trained context, requires one full attention cache, and rejects context shifting. A caller must see both the requested size and the prefix marker on the live slot. The same model and settings remain in use for the whole queue.

A longer context requires more memory. Only combinations with rows in the [results](requests/summary.md) have measurements. These studies use three CPU workers on one Linux virtual machine, short greedy answers, fixed input IDs and complete vocabulary checks. They establish numerical agreement for those cases. Use the separate paired measurements to assess wall time.

## Verify the recorded build

From the repository root on Linux, use Python 3.11 or newer. The optional history check reconstructs the measured Git tree in a temporary object directory and checks all 333 files of the [source export](export.sha256). It requires the measured base commit and Git history. The other checks work in a source archive.

~~~bash
d="$PWD/results/desktop/batching/prefix-blocks/long"
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py"
python3 -BS "$d/verify.py" --history .
(cd "$d/requests" && python3 -BS archive.py && python3 -BS test_records.py && python3 -BS test_archive.py)
~~~

The measured server was an incremental GNU 14.2.0 Release build against b13171, after replacing the preceding experimental sources in a private build directory. The [compiler log](receipts/compile.log.gz), [executable digest](receipts/binaries.sha256), [Python suite](receipts/python.log) and [native boundary check](receipts/blocks.log) describe that build. The private export passed 351 Python tests with four skips. Pass `--server` to the verifier only with the original binary. A fresh build can have a different digest.

## Reproduce the candidate

Use the [Linux build dependencies](../../../../../DESKTOP.md#linux-x86-64). These commands create a clean export and apply the exact measured changes. The main checkout supplies the published fixtures.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/long"
work=$(mktemp -d)
source="$work/source"
mkdir "$source"
git archive ab8a3276554d009cbd85dbbbcc28896c5c52fa7373d807793cd8c69835263b65 \
    src scripts tests Makefile README.md DESKTOP.md llmcpu.ps1 | tar -x -C "$source"
gzip -dc "$d/long.patch.gz" | patch --batch --fuzz=0 -p1 -d "$source"
python3 -BS "$d/verify.py" --source "$source"
ln -s "$PWD/results" "$source/results"
c++ -std=c++17 -Wall -Wextra -Werror "$source/tests/prefix_blocks.cpp" -o "$work/boundaries"
"$work/boundaries"
python3 -BS "$source/tests/test_prefix_blocks.py"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git "$source/.deps/llama.cpp"
test "$(git -C "$source/.deps/llama.cpp" rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
cmake -S "$source/src/desktop" -B "$source/build/linux" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF
cmake --build "$source/build/linux" --target llama-server --parallel 3
binary="$source/build/linux/bin/llama-server"
for model in granite-moe qwen3-0.6b
do
    python3 "$source/scripts/fetch_desktop.py" "$model"
done
cd "$d/requests"
~~~

In the same shell, use the [replay instructions](requests/README.md#replay). Each archived proof checks the nine-request sequence against fresh computation and an independent recomputation control. Timing requests must reference a passing proof from the same executable and exact context.
