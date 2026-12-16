# GPT-OSS 20B queues with selected expert reads

[Results](summary.md) · [Collector](collect.py) · [Build receipt](build.json) · [Source change](release.patch.gz)

The first short question on a cold server can spend much of its time waiting for model pages. A longer prompt may touch most experts and leave little for a reader to do on the next question. This experiment tests whether [requesting the three projections together](../../../../read-ahead.md#reading-gpt-oss-without-a-pack) also helps a queue that [reuses the preceding prompt](../integrated/README.md). The reader uses the current layer’s actual routing decision. Every selected expert contributes to inference. The [STBLarge experiments](../../../../read-ahead.md#testing-the-stblarge-idea) describe the motivation and other scheduling choices.

On the candidate build, use one mapped 2,048-token slot on Linux with three CPU workers. Compare the following commands on the same JSON Lines file.

~~~bash
python3 scripts/batch_prompts.py gpt-oss-20b questions.jsonl --reuse-prefix --threads 3 --steps 96
python3 scripts/batch_prompts.py gpt-oss-20b questions.jsonl --reuse-prefix --threads 3 --steps 96 --tuned-ops
~~~

Both commands map the original 11.28 GiB GGUF. The second chooses `stream-gguf` internally. It checks the server’s `llmcpu_prefix_reads` field and reports reader coverage on standard error. `--recompute-prefix` also supports this reader. Keep the ordinary sliding cache, omit `--answer-only` for this comparison and leave partial blocks and window scheduling off.

## Checks and timing

The [controller](reads.py) uses the batch launcher, greedy generation and the ordinary GPT-OSS conversation template. A short arithmetic question precedes the three [directory questions](../integrated/cases.py). The first directory question starts without a cache hit. Its two follow-ups can reuse one 256-token block each. The template includes a date, so the historical comparison counts only decisions with matching input histories. The four current checks require the same inputs and full vocabulary score digests across mapped and tuned reads with both prefix settings. Each digest covers 201,088 FP32 values before sampling. Reports retain the final answers and hashes of the generated token IDs and text.

A tuned launch needs one routing record per uncached prompt chunk and each generated token except the last. The [GPT-OSS graph](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/openai-moe.cpp#L105-L131) narrows the final expert layer to positions that predict a token. Earlier prompt chunks therefore have 23 expert layers and 69 projections. The final prompt chunk and each generation step have 24 layers and 72 projections. All require zero fallbacks.

The [verifier](collect.py) checks those counts against the evaluated prompt length after cache hits. For example, 339 positions require a 256-position chunk and an 83-position chunk. With a 256-token hit only the 83-position chunk remains. A prompt ending exactly on a 256-position boundary still uses all 24 layers in its last chunk. A preliminary check incorrectly expected 24 expert layers on every chunk. It was rejected before timing and the comparison was restarted.

Each of the first 23 layers selects four of 32 experts per input position, with three 2,880 by 2,880 MXFP4 matrices per expert. A final position adds exactly four expert selections in the last layer. Hinted payload can be smaller than selected payload because the runtime skips resident ranges. The operating system may delay, overlap or ignore advisory reads. Hint counts cannot establish disk traffic.

The timing study requires the scored comparison first. Each launch reuses prefixes and runs without full score tracing. Four pairs start in AB, BA, BA, AB order on logical CPUs 0, 2 and 4 of an AMD EPYC 9V74 Linux guest. A uses ordinary mapping. B uses selected expert reads. The controller checks the GGUF’s identity and requests eviction of that file’s clean cached pages. Every timed launch requires zero resident GGUF pages before startup. Other process, filesystem and storage caches can remain warm. Only the start of the queue has this condition. Prefer an idle machine and a dedicated model file.

Timing starts just before the call to `batch_prompts.main()`. The first answer interval ends when the first complete JSON line is delivered. The directory interval covers the next line. The follow-up interval covers both remaining lines. Last line counts the whole wait up to that point. Whole queue also includes shutdown. These measurements exclude the parent Python process startup, model hash and eviction checks. The [statistics](captures.json) retain the four paired ratios and all order splits. The trial covers one question sequence on one Linux guest.

## Verify without a model

The launcher starts with the [352 historical source paths](../../dense/partial/launch.sha256) and checks `scripts/table_prompts.py` and `tests/test_table_prompts.py` against their [published hashes](../../dense/long/focus/after.sha256). The launcher accepts 354 paths or 357 with all three gap scheduler files. It checks every path, excluding the server and driver from these counts.

Use Python 3.11 or later at the repository root. `--complete` requires both reports. In the original Git history, `--history` compares the [base source](parent.sha256) with its [commit](base.txt) and verifies that applying the recorded change or [regenerating it](patch.py) produces the [same five edits](after.sha256). The [archive writer](../../dense/partial/collect.py) preserves the original JSON and console bytes in gzip files.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/gpt-oss/layer-queue
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/test_reads.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat the experiment

Use the [desktop build requirements](../../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 in `.deps/llama.cpp` and the original model in `models`. The controller requires a Linux host with 4 KiB pages and logical CPUs 0, 2 and 4 available. Both arms must report the AVX-512 VNNI MXFP4 and Q8_0 kernels. Keep the check and timing launches on the same template date. The timing helper requires a private, owned model file with a single link and takes an advisory lock. It never drops the system page cache.

The [selector fixture](native.py) compiles the real CMake admission policy and metadata fields with synthetic model and cache guards. Both variants run on Linux. The second disables the Linux branch for this test. Toolchain and path differences can change executable hashes, so keep the fresh launch manifest with the new records.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/prefix-blocks/gpt-oss/layer-queue"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
for item in .deps results models; do ln -s "$PWD/$item" "$s/$item"; done
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
python3 -BS "$d/native.py" "$s" "$w/selector.cpp"
for mode in LINUX_GATE WITHOUT_LINUX_GATE; do
    c++ -std=c++17 -O2 -Wall -Wextra -Werror -D"$mode" -I"$s/src/desktop" "$w/selector.cpp" -o "$w/$mode"
    "$w/$mode"
done >"$w/native.log"
cmp "$w/native.log" "$d/native.log"
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cp "$d"/{parent,source,after}.sha256 "$w/"
args=(--source "$s" --pins "$w/launch.sha256")
python3 -BS "$d/reads.py" prepare "${args[@]}" --server-sha "$server"
python3 -BS "$d/reads.py" preflight "${args[@]}" --server-sha "$server"
cmd=(taskset -c 0,2,4 python3 -BuS "$d/reads.py")
f="$w/oss132"
"${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
"${cmd[@]}" time "${args[@]}" --proof "$f-check.json" --out "$f-time.json" >"$f-time.log" 2>&1
python3 -BS "$d/reads.py" audit --pins "$w/launch.sha256" --out "$f-check.json" | cmp - "$f-check.log"
python3 -BS "$d/reads.py" audit --pins "$w/launch.sha256" --proof "$f-check.json" --out "$f-time.json" | cmp - "$f-time.log"
~~~
