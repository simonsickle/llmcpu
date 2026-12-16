# Recognizing Qwen2.5’s opening JSON fence

The [earlier Qwen2.5 check](../serve/summary.md) accepted longer forecasts on both lists but made no early guess. The delivered token IDs include a Markdown code fence before the opening bracket. The visible answer starts directly with a bracket. The [first matcher](../schema_forecast.hpp) works from the delivered token pieces, so it missed the start of this array.

The [five-line change](fence.patch.gz) recognizes exactly three backticks, lowercase `json` and a line feed at the very beginning. It advances a temporary view by eight bytes and tries the same first-item check. The tokens, grammar and accepted prefix stay intact. The target model still verifies every proposed ID. The [optional piece check](pieces.py) reads the opening token pieces from Qwen2.5 1.5B Q4_K_M metadata.

## Native checks

The [fixture](fence.cpp) compares 96 pairs of fenced and bare prefixes with one to 16 spaces of indentation. It checks malformed and repeated fences, unsupported source text, the six opening token IDs, literal precedence, a rejected trial, the 15-token first-guess limit and reset at the next request. It also runs the [original checks](../trace.cpp) against the changed source. Both optimized and sanitizer builds must pass. The [native receipts](native.json) contain the logs and hashes. This synthetic test uses a byte tokenizer for the proposed text and makes no timing claim.

Use Python 3.11 or later and GNU patch from the project root. The [verifier](verify.py) compares the [generated change](candidate.patch.gz) and [incremental Git diff](fence.patch.gz) to the [full four-file diff](release.patch.gz) against [the base revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113). The [link check](link.py) compares the [server build](link.json) with the prior build. The [launch manifest](launch.sha256) must differ only in the forecast header and executable. Use `--history` for an additional check against the original Git revision.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/fence
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

To rerun the C++17 fixtures with GCC on Linux, use a fresh directory on an executable filesystem.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/fence
w=$(mktemp -d)
python3 -BS "$d/verify.py" --unpack "$w/src"
bash "$d/trace.sh" "$w/src" "$w/replay"
python3 -BS "$d/verify.py" --fresh "$w/replay"
~~~

To build the complete variant, start with a clean export of the base revision in `s`, including the pinned b13171 checkout at `$s/.deps/llama.cpp`. These commands apply the full change once and verify the [source identities](after.sha256). A separate build can embed other paths and produce a different program hash.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/grammar-qwen/forecast/fence"
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
(cd "$s" && sha256sum -c "$d/after.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF
ninja -C "$s/build/linux" -j3 llama-server
~~~

The recorder options `--record` and `--source` check the original server and native programs on the recording host.
