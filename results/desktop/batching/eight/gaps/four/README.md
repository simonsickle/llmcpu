# Indexed attention for four CPU slots

This experiment extends the [owned-microbatch implementation](../README.md) to four independent streams. It keeps the `exact` policy and enables grouping across gaps only when the server receives exactly `LLMCPU_SLOT_GAPS=1`. These are experimental patches. The standard launcher clears inherited tuning flags.

The four-slot path accepts the supported Qwen3 0.6B Q8_0 and Granite MoE Q4_K_M layouts. It checks automatic repacking or the mapped helper's `LLMCPU_DEMAND=1` with mmap and repacking disabled. Each slot has 256 or 512 FP16 cache cells. The eight-slot predecessor keeps its repacked, 256-cell restriction. Compare each weight layout with its own reference.

## Why test four slots?

In four earlier repacked [score runs](../../release/README.md), the baseline left 26 opportunities to merge generation calls. Of these, 18 involved three streams. A fixed stride can save a call for a separated pair but cannot combine `0, 1, 3` or `0, 2, 3` into one view.

| Earlier four-slot control | All calls including prompts | Inferred generation steps | Sparse pairs | Sparse triples |
| --- | ---: | ---: | ---: | ---: |
| Fixed queue, Qwen3 | 73 | 49 | 1 | 7 |
| Fixed queue, Granite | 71 | 50 | 1 | 4 |
| Natural stops, Qwen3 | 63 | 41 | 4 | 2 |
| Natural stops, Granite | 58 | 35 | 2 | 5 |

The [counting script](opportunity.py) checks the original score lineage and excludes warmup and reset probes. The trace has no scheduler step markers. The script joins successive generation calls in ascending slot order until a prompt or a restart in slot order. Every inferred step must match all requests with outputs still due. A sparse step took two calls in the old trace and could fit one here. Arrivals, graph reuse and map overhead can change actual latency. These counts do not measure speed.

## Preserving the attention boundary

Only generation positions 1 through 255 may share a graph. At 512 logical columns the CPU can use a different single-stream reduction. For a 512-cell cache the server first runs the read-only allocator search. If a selected stream already needs the larger mask or its next write reaches cell 256, the scheduler takes a singleton. It checks the physical write indices again during sparse allocation.

For first slot `f`, last slot `l` and physical cache capacity `W`, the K/V view spans `(l − f) × W + 256` cells. Within this view, column `c` of slot `s` reads row `(s − f) × W + c`. With `W=512` the view includes intervening padding, but the map never selects it. The original 256-column causal mask still belongs to each participating stream. The graph retains the v3 ownership and reuse checks.

The [build receipt](build.json) binds the seven edits, full tree IDs, executable, [compiler and test logs](logs.json.gz), [private session script](session.sh.gz) and [scope output](scope4.txt). The incremental build reused a cache named `long64`. Its source parent was `gapsafe62`. The Python suite ran 353 tests with four skips. C++ fixtures covered all 15 nonempty masks at both capacities. The [scope fixture](scope4.cpp) uses dummy memory and tensor metadata to exercise the actual probe, view and ownership code with a stale stream, 255/256 writes, nested calls and early returns. It does not evaluate a model.

## Verify the captures

Run from the repository root with Python 3.11+. The last command uses local Git history to reconstruct the original three SHA-256 tree IDs without changing the index or checkout.

~~~bash
d=results/desktop/batching/eight/gaps/four
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/native4.py"
python3 -BS "$d/opportunity.py"
python3 -BS "$d/test_native4.py"
python3 -BS "$d/native4.py" --history .
~~~

## Rebuild on Linux

Use the [desktop prerequisites](../../../../../../DESKTOP.md#linux-x86-64), CMake 3.24+, Ninja and a C++17 compiler. The three patches must be applied in order. A fresh build can change the executable digest.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/eight/gaps/four"
base=16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517
work=$(mktemp -d)
src="$work/source"
mkdir -p "$src/.deps"
git archive "$base" src scripts tests Makefile README.md DESKTOP.md llmcpu.ps1 | tar -x -C "$src"
cd "$src"
gzip -dc "$d/../../release/candidate.patch.gz" | git apply -
gzip -dc "$d/../gapsafe62/release.patch.gz" | git apply -
python3 -BS "$d/../native.py" --tag gapsafe62 --source "$src"
gzip -dc "$d/release.patch.gz" | git apply -
python3 -BS "$d/native4.py" --source "$src"
c++ -std=c++17 -Wall -Wextra -Werror tests/slot_windows.cpp -o "$work/window"
env -u LLMCPU_SLOT_GAPS "$work/window"
LLMCPU_SLOT_GAPS=1 "$work/window"
LLMCPU_SLOT_GAPS=01 "$work/window"
python3 -BS "$d/scope4.py" --source "$src"

git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_PROFILE=OFF -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF
cmake --build build/linux --target llama-server --parallel 1
build/linux/bin/llama-server --version
sha256sum build/linux/bin/llama-server
~~~
