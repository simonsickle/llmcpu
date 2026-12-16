# Long-context Qwen3 requests

[Verified results](summary.md) · [HTTP captures](captures.json) · [Native build](build.json) · [Kernel experiment](../README.md)

This study moves the [two-head AVX-512 kernels](../native/kvwide.cpp) into the actual CPU server. It uses the [two-file edit](release.patch.gz) over [4bfc296](https://github.com/simonsickle/llmcpu/commit/4bfc296f274974d380deace48105484fd8ded5cbca79a3aff900e69610fe0335). The server passes its existing typed value steps directly to the kernels. Its ordinary mask, key partitions, online softmax and cross-worker reductions remain in place.

The HTTP test compares two resident copies of the same CPU server, one at a time. The only change between them is `LLMCPU_KV512=1` on the second server. `LLMCPU_GROUPED_KV` stays unset. Both servers use Qwen3 0.6B Q8_0, one 4,096-position FP16 KV slot, a 4,096-token batch and 256-token microbatches. Both CPU masks select 0, 2 and 4 with strict placement and polling disabled. There are no drafts, checkpoints, context shifts or GPU layers.

## Score and dispatch evidence

The driver tokenizes a synthetic employee directory and appends questions with distinct identifiers. It sends the exact token arrays to `/completion`. Each request delivers 16 greedy IDs with EOS suppressed. The first ID comes from the last prompt position. The next 15 come from successive decode calls. The two arms must agree on all IDs, response text and SHA-256 digests of all 151,936 pre-sampling FP32 scores at each position. The full check compares 128 vector pairs including two cache replays, or 19,447,808 FP32 values. This checks agreement with the same executable's default dispatch on the same layout.

| Prompt IDs | Reused | Purpose |
| ---: | ---: | --- |
| 2,033 | 0 | Last decode sees exactly 2,048 keys |
| 2,034 | 1,792 | The last decode sees key 2,049 at zero-based position 2,048 |
| 2,048 | 0 | Full prompt at the threshold |
| 2,049 | 0 then 2,048 | Full prompt then identical replay, retaining eight complete blocks |
| 3,584 | 0 | Longer full question |
| 3,585 | 0 then 3,584 | Full prompt then identical replay, retaining fourteen complete blocks |

The 2,034-ID input diverges at index 1,792 from the preceding shorter question. b13171 always re-evaluates the last token of a fully cached prompt. The two timed lengths each end one token beyond a block boundary. This permits reuse of complete 256-token blocks while preserving the last singleton prompt operation. The controller requires the exact server-side cached and processed token counts, per-slot score positions and delivered IDs. Each cache replay must reproduce the corresponding uncached scores.

The candidate checks both the padded KV width and visibility of key 2,049. The positive dispatch marker is emitted once per process. The score trace must place that first marker between the last input view of the 2,034-ID request and its corresponding output scores. No such marker is permitted on the default server or with `--avx2`. The trace establishes first selection. It cannot count all later attention operations. The short smoke test instead uses 257 prompt IDs and one cached replay, entirely below the threshold.

## Timings

The timed process pair must be linked to its own verified full check by exact file digest, model, executable, driver, helper files, tokens and settings. Per-token delivery tracing stays on. Full-vocabulary hashing is disabled. Each length starts with two untimed requests per server, first uncached and then cached. Each of eight measured pairs repeats the same question, requiring exactly one prompt token to be processed. The first server in each pair follows A B B A B A A B, where A is default. The other server may use at most one scheduler tick during each measured request.

The primary wall interval starts with the first complete streamed token event and ends with the sixteenth. This excludes tokenization, startup, prompt processing and first-token latency. The report separately retains the server's generation interval, time to first token, whole-request time and prompt-processing time. Each ratio divides A's elapsed time by B's within the pair. Values above one favor B. Ratios are specific to these two repeatedly queried contexts. The synthetic material and fixed generation length do not establish answer quality.

## Check the archived evidence

From the repository root, use Python 3.11+ with no weights or running server. The last command also reconstructs the original staged Git tree in memory.

~~~bash
d=results/desktop/kv-wide/server
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py"
python3 -BS "$d/test_serve.py"
python3 -BS "$d/test_archive.py"
python3 -BS "$d/buildproof.py" --history .
~~~

The [build receipt](build.json) binds the staged source, server, regression checker, [session scripts](scripts.json.gz) and [compiler and test logs](logs.json.gz). The Linux x86-64 run used GNU C++ 14.2, pinned llama.cpp b13171 and a verified 333-file source export. The main suite ran 353 tests with four skips. The standalone slot windows and 9,261 prefix limits passed. The recorded general regression tests passed with the option unset and enabled. Their equal logs establish regression coverage only.

An additional [direct test](unit/paired_attention.inc) called the same `llmcpu_kv_chunk` interface. For each of 33 worker partitions it compared the partial maxima, sums, outputs and surrounding guards byte for byte with a reference call before the thread reduction. Twelve partitions selected AVX-512 with the option enabled. The default and six negative controls selected none. Cases include two and four workers, padded mask widths, 2,048 versus 2,049 visible positions, absent masks, capped scores and lengths beyond 4,096. The [unit receipts](unit/session.json.gz) bind the original linker, source files, static CPU library hash and per-control logs.

The [offline checker](archive.py) reconstructs the exact printed transcript for every capture. `--complete` requires the short smoke, mapped and repacked score proofs, restricted mapped AVX2 proof and both eight-pair timing runs. To add a capture from this exact executable, use `--add FILE.json --seal` with its matching `.log`. Existing entries are immutable. The capture index and uncompressed JSON hashes bind every timed series to its own score proof.

### Integrated test and compiler checks

The [integration receipts](unit/compilers.json.gz) preserve two separate source diffs over `47f806a`, both source checks and the compiler scripts and transcripts. The first diff adds the standalone fixture to `check-kquants`. The complete Linux checker linked against the server build's static CPU library and passed with the feature on and off. Its new fixture selected 12 and 0 of 33 worker partitions respectively.

The first Windows cross-compilation failed because Clang required the explicit `evex512` target feature. The revised diff adds it for Clang 19 or newer. Under GCC the preprocessed attention source and the complete Linux attention object matched the measured build byte for byte after mapping source paths. Clang 20.1.2 produced x86-64 Windows COFF objects for both the attention implementation and the integrated checker. Disassembly showed ZMM-width FP16 conversion instructions. No Windows executable was run.

`buildproof.py --history .` reconstructs the HTTP study tree and both integration trees. To extract the corrected production patch separately, use `python3 -BS "$d/buildproof.py" --write-production-patch NEW.patch`. Apply it directly to `47f806a` in a fresh export. It already includes the attention changes. The original HTTP measurements below remain tied to the earlier executable.

## Build the historical source

Use x86-64 Linux with AVX-512 VNNI, CPU IDs 0, 2 and 4 available, GNU C++, CMake 3.24+ and Ninja. Follow the [CPU setup guide](../../../../DESKTOP.md#linux-x86-64). The build below creates a new source tree and requires the Qwen3 0.6B model under the checkout's `models/` directory.

~~~bash
set -euo pipefail
root=$PWD
driver="$root/results/desktop/kv-wide/server"
base=4bfc296f274974d380deace48105484fd8ded5cbca79a3aff900e69610fe0335
work=$(mktemp -d)
repo="$work/source"
mkdir -p "$repo/.deps"
git archive "$base" src scripts tests | tar -x -C "$repo"
ln -s "$root/models" "$repo/models"
cd "$repo"
gzip -dc "$driver/release.patch.gz" | git apply -
python3 -BS "$driver/buildproof.py" --source "$repo"
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF -DLLMCPU_TEST_AVX2_ONLY=OFF
cmake --build build/linux --target llama-server check-kquants --parallel 3
binary="$repo/build/linux/bin/llama-server"
"$binary" --version
c++ -std=c++17 -Wall -Wextra -Werror tests/slot_windows.cpp -o "$work/windows"
"$work/windows"
c++ -std=c++17 -Wall -Wextra -Werror -Isrc/desktop "$root/results/desktop/batching/prefix-blocks/limit.cpp" -o "$work/limits"
"$work/limits"
env -u LLMCPU_KV512 build/linux/bin/check-kquants
LLMCPU_KV512=1 build/linux/bin/check-kquants
bash "$driver/unit/run.sh" "$work/unit"
cd "$root"
~~~

## Capture new requests from the repository root

Point `repo` and `binary` to the same patched tree and server. The model must be under `$repo/models/qwen3-0.6b/`. The launcher uses loopback, an ephemeral per-process API key and unlinked temporary files for server diagnostics. The JSON contains the controlled flags, CPU masks, selected diagnostics and request records. It omits the keys.

~~~bash
set -euo pipefail
: "${driver:?Set driver to the directory containing serve.py}"
: "${repo:?Set repo to the patched source tree}"
: "${binary:?Set binary to the matching llama-server}"
out=$(mktemp -d)
sha=$(sha256sum "$binary" | cut -d' ' -f1)
run=(taskset -c 0,2,4 python3 -BuS "$driver/serve.py")
args=(--repo "$repo" --binary "$binary" --server-sha "$sha" --weights mapped)
python3 -BS "$driver/test_serve.py"
for phase in smoke check
do
    "${run[@]}" "$phase" "${args[@]}" --out "$out/$phase.json"
    python3 -BS "$driver/serve.py" audit --out "$out/$phase.json"
done
"${run[@]}" time "${args[@]}" --proof "$out/check.json" --out "$out/time.json"
python3 -BS "$driver/serve.py" audit --out "$out/time.json" --proof "$out/check.json"
~~~

For a repacked comparison change `--weights mapped` to `--weights repack`. For the restricted control add `--avx2`. Keep the proof and timings together in a fresh directory for each configuration.


## Recheck a promoted build

The [promotion helper](promote.py) works with an independently rebuilt server and its matching source root. Supply the Git revision containing the launcher files. It verifies both launchers against that commit, including `scripts/batch_prompts.py` even though the HTTP driver does not use that script. Only the pinned `scripts/local.py` digest can change in the copied measurement protocol. The other runtime helpers, prompts and original archive stay fixed. For the KV source the helper accepts the measured bytes or one separately pinned revision. Its Clang 19+ branch explicitly adds the EVEX512 target feature for 512-bit intrinsics. Removing that exact preprocessor branch must recover the measured file byte for byte. If the production tree includes `tests/paired_attention.inc`, its bytes must also match the standalone guard. A digest identifies a local binary. Use a fresh build to establish which source generated it.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/server"
repo="$PWD"
binary="$repo/build/linux/bin/llama-server"
work=$(mktemp -d)
trial="$work/promoted"
python3 -BS "$d/promote.py" prepare --repo "$repo" --revision HEAD --binary "$binary" --work "$trial"
sha=$(cut -d' ' -f1 "$trial/server.sha256")
taskset -c 0,2,4 python3 -BuS "$trial/driver/serve.py" check --repo "$repo" \
    --binary "$binary" --server-sha "$sha" --weights mapped --out "$work/check.json" >"$work/check.log" 2>&1
python3 -BS "$d/promote.py" verify --repo "$repo" --binary "$binary" --work "$trial" --reports "$work/check.json"
~~~

Pass fresh, matching JSON and console files for other archived configurations the same way. The verifier rechecks runtime identities, dispatch, prompt and cache counts, every UID, all outputs and all FP32 row hashes. It permits new executable hashes, clock values and incidental diagnostic lines. Only full score checks qualify. The historical timing reports stay attached to the original executable.
