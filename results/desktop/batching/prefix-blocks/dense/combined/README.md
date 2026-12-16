# Complete prompt blocks on two mapped Q4_K_M models

The [six-file source change](release.patch.gz) extends the public Qwen3 launcher and desktop runtime. Both `qwen2.5-1.5b` and `qwen3-4b` use one CPU slot with a 2,048-token context and 256-token microbatches. The native guard checks the model alias and architecture, one file mapping with the expected basename and byte count, the output head and seven projections in every layer, CPU-only execution with matching worker counts and an ordinary F16 cache. The model must have at least four rows per worker in each projection. Qwen2.5 allows up to 64 workers. Qwen3 allows up to 256. These limits are admission bounds. Start with three workers for the comparison.

Two changes isolate the new path.

- `LLMCPU_PREFIX_DENSE` names the requested model. The command client verifies both the returned alias and `llmcpu_prefix_block=256` before the first request. The separate `LLMCPU_SLOT_DENSE` control still applies only to parallel queues. Qwen3 4B requires a prefix mode in this client.
- Both prefix modes use identical CPU controls, chunk sizes and prompt order. Reuse ends at the largest common 256-token block before the last token of each prompt. A matching answer from an earlier turn cannot extend it. The launcher rejects `--partial-prefix`, `--prefix-window` and `--answer-only` on these two models.

## Checked source and native build

[Build hashes](build.json) · [Launcher and native changes](release.patch.gz) · [Build records](native.json.gz) · [Parent launcher](../../../../kv-wide/four/preset/README.md)

A synthetic [fixture](fixture.cpp) checked 252 selector cases. Both test-suite runs completed 389 tests with four skips in the temporary exports. The [link driver](link_delta.py) found the two objects that consume the shared slot header. It checked the compiler options, rebuilt the generated server and context objects, and replaced them in copies of the corresponding static libraries. A second link using the unmodified inputs reproduced the original Linux server byte for byte. The native checks address model selection and the build. They do not measure queue performance.

### Verify offline

Run from the project root with Python 3.11 or newer and GNU patch. The verifier replays the prior launcher change, applies the six-file patch to the recorded inputs and checks every input to the server link. The saved records need no model or binary.

~~~bash
d=results/desktop/batching/prefix-blocks/dense/combined
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

### Repeat on Linux

Complete the [two clean builds](../../../../kv-wide/four/rebuild/README.md#repeat-the-two-builds) first. Keep `s` pointing to the source export with the clean builds. Use the same Linux build environment with GCC 14.2, CMake and Ninja. The example uses the CMake unity object name from this configuration. The link driver checks it against the actual build dependencies.

~~~bash
set -euo pipefail
p="$PWD/results/desktop"
d="$p/batching/prefix-blocks/dense/combined"
work=$(mktemp -d)
candidate="$work/src"
mkdir "$candidate"
cp -a "$s"/{src,scripts,tests,examples,README.md,DESKTOP.md,llmcpu.ps1,Makefile} "$candidate/"
for k in "$p/kv-wide/four/preset" "$d"; do
    gzip -dc "$k/release.patch.gz" | patch -d "$candidate" -p1 -F0 --batch --forward -s
done
ln -s "$PWD/.deps" "$candidate/.deps"
ln -s "$PWD/results" "$candidate/results"
python3 -BS "$d/verify.py" --source "$candidate"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$candidate/src/desktop" -I"$d/../fixture" \
    "$d/fixture.cpp" -o "$work/guard"
"$work/guard"
cmake -S "$candidate/src/desktop" -B "$candidate/build/linux" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DLLMCPU_TEST_AVX2_ONLY=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
python3 -BS "$d/link_delta.py" "$s/build/linux" "$candidate/build/linux" "$work/relink"
(cd "$candidate" && python3 -B -m unittest discover -s tests -p 'test_*.py')
~~~

A clean full build in a different directory can produce a different server digest. For a new model comparison put the mapped models under the candidate’s `models` directory and hold the binary and worker count fixed.
