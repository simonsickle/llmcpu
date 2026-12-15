# Keeping active CPU streams together after a gap

When one request finishes, the remaining slot IDs might be `0, 2, 5`. The [eight-slot server](../release/README.md) splits them into three single-row calls. A fixed-stride view can group `0, 2`. An indexed attention read can group all three without moving the cached keys and values.

These experiments start independently from the same [eight-slot patch](../release/candidate.patch.gz). Apply just one additional patch per export. **Use `gapsafe62` for the indexed variant.** Server hashes distinguish the two implementations with the same `rows` trace marker.

| Build | Extra patch | Server SHA-256 prefix | What it tests |
| --- | --- | --- | --- |
| [strides62](strides62/build.json) | [Fixed stride](strides62/release.patch.gz) | `07dc22376834` | Groups strictly increasing arithmetic progressions, including any pair |
| [gapsafe62](gapsafe62/build.json) | [Indexed v3](gapsafe62/release.patch.gz) | `2efe04c5927a` | Groups any strictly increasing subset and binds the map to one live microbatch |
| [gaprows62](gaprows62/build.json) | [Indexed v2](gaprows62/release.patch.gz) | `291489356b78` | Engineering pilot only. A scheduler reservation could see a mapping intended for a live graph |

## Scope and checks

All three builds require the `pool8` configuration and exactly `LLMCPU_SLOT_GAPS=1` for the new grouping. These are experimental server controls. The regular client clears inherited tuning flags. The study driver sets the flag on its selected server after that cleanup. Eligible batches use one output token per active slot, ordered IDs from 0 to 7, eight independent 256-cell FP16 KV streams and CPU flash attention. Prompts stay separate. Only the supported Qwen3 0.6B Q8_0 and Granite MoE Q4_K_M layouts qualify.

* **Fixed stride.** For a run starting at `f` with step `d`, the K and V views start at the ordinary stream `f`. They advance by `d` whole streams per logical row. The allocator checks each stream and write index. Full reservation views keep their ordinary strides.
* **Indexed reads.** Columns within each slot keep the same order and causal mask. A logical column `c` for slot `s` uses row `(s − f) × 256 + c` in the K/V span starting at `f`. The largest index is 2,047. At most seven live streams can have a gap, so the shared 32-bit map uses at most 7,168 bytes. The backend reads the map through `ggml_flash_attn_ext_rows`. Creating and reading this map costs work.
* **Graph lifetime.** In v2 a thread-local plan could affect an unrelated reservation before the live graph was built. V3 checks the cache owner during allocation and the exact owned microbatch data pointer during graph construction, reuse and input filling. The [upstream reuse check](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-graph.h#L927-L961) compares the entire sequence ID list. The input check also verifies the map shape. V3 fills the indices again on reuse. The [scope test](scope.cpp) uses the extracted v3 guards with dummy contexts and checks distinct same-ID reserve storage, nested calls, owner changes, thread isolation and cleanup after early exits. This is an isolated control-flow test. It does not invoke the llama.cpp scheduler.

Counting each nonempty occupancy mask once, the [independent address test](test_native.py) finds **576** adjacent-only calls, **469** fixed-stride calls and **255** indexed calls. This count assumes one eligible continuation per live slot in sorted order. Real request arrivals, prompt work and map overhead can change the result. These build and address checks establish no throughput or model-quality result.

## Verify without a compiler or model

Use Python 3.11+ from the repository root. The first three commands need only this directory and the sibling release manifest and patch. The last command uses the original Git history to reconstruct all four tree IDs in memory, with no index or checkout changes.

~~~bash
d=results/desktop/batching/eight/gaps
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/native.py"
python3 -BS "$d/test_native.py"
python3 -BS "$d/native.py" --history .
~~~

Each build manifest binds the full server hash, source preimages and postimages, release patch and original stage logs. `logs.json.gz` contains the original UTF-8 text by filename, including compiler warnings, the incremental source changes, runtime version, server strings, test output and timestamped launcher transcript. All three builds passed the C++ window fixtures and the Python suite ran 353 tests with four skips per build. The stride fixture selects both modes explicitly. Its three process launches alone cannot establish parsing of the environment flag. The [separate v3 scope receipt](scope.txt) covers unset, `01` and `1`.

The archived [session script](session.sh.gz) documents the original private incremental build. Its argument lists are in the manifests under `invocation`. Each ran with `JOBS=1 taskset -c 1` on Linux x86-64 using GNU C++ 14.2.0. The preceding tag identifies the old build cache. The patch parent is always the eight-slot tree `21e7e48690c9…`. Rebuilding elsewhere can change the executable digest.

## Rebuild one variant in a fresh directory

Follow the [Linux desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64). These commands use CMake 3.24+, Ninja and a C++17 compiler. Run the whole block again with `tag=strides62` for the fixed-stride variant.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/eight/gaps"
base=16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517
tag=gapsafe62
work=$(mktemp -d)
src="$work/source"
mkdir -p "$src/.deps"
git archive "$base" src scripts tests Makefile README.md DESKTOP.md llmcpu.ps1 | tar -x -C "$src"
cd "$src"
gzip -dc "$d/../release/candidate.patch.gz" | git apply -
python3 -BS "$d/native.py" --parent "$src"
gzip -dc "$d/$tag/release.patch.gz" | git apply -
python3 -BS "$d/native.py" --tag "$tag" --source "$src"

c++ -std=c++17 -Wall -Wextra -Werror tests/slot_windows.cpp -o "$work/window"
env -u LLMCPU_SLOT_GAPS "$work/window"
LLMCPU_SLOT_GAPS=1 "$work/window"
LLMCPU_SLOT_GAPS=01 "$work/window"
if [[ "$tag" = gapsafe62 ]]; then
    python3 -BS "$d/scope.py" --source "$src"
fi

git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_PROFILE=OFF -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF
cmake --build build/linux --target llama-server --parallel 1
build/linux/bin/llama-server --version
sha256sum build/linux/bin/llama-server
~~~

CMake checks the full pinned b13171 commit and applies its hooks to private build-tree copies. `--parent` and `--source` check the recorded native and client files, including required absences, at each stage. The direct window and scope fixtures can also be run before cloning llama.cpp.
