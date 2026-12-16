# Handling an early end token in a Qwen3 draft

[Model checks](summary.md) · [Decision counts](captures.json) · [Native checks](native.log) · [Build record](build.json) · [Patch](release.patch.gz)

A draft can propose several tokens before the target model checks them. When both models choose the same end-of-generation token (EOG) before the last proposal, llama.cpp b13171 stops verification there. The previous draft cache check treated that result as an incomplete match and rejected it. The [change](patch.py) lets the response end normally and discards the unused draft rows.

For example, suppose the draft proposes `A, EOG, B` and the target agrees through `EOG`. The sampler returns `A, EOG`. The server counts one accepted proposal and one final target decision. The draft cache already contains the anchor and `A`, so it needs no extra computation. The ordinary rollback drops the end token and everything after it from the cached sequence.

The [sampler](https://github.com/ggml-org/llama.cpp/blob/b13171/common/sampling.cpp#L698-L729) treats a match on the **last** proposal differently. It samples an additional target token, even if the proposal was EOG. The server ends the response at EOG, leaving the bonus token undelivered. Omitting that bonus from the sampler result would still be invalid.

## Native regression test

The [probe](native.py) checks the source hashes and extracts the verification loop and the server's cache update from the pinned sources. It verifies byte-for-byte inclusion in the generated sampler and server. It also reconstructs the previous header and checks its SHA-256 against the parent.

The [C++ test](early.cpp) supplies scripted target choices, two EOG IDs and a small in-memory cache. It runs the real acceptance logic in isolation, so reproducing the old rejection requires no live server. It compares the retained cache with direct replay after every successful verdict.

| Test across proposal counts 1–15 | Cases | Required result |
| --- | ---: | --- |
| Matching EOG before the last proposal | 105 | Parent rejects, corrected version accepts with no catch-up |
| Matching EOG on the last proposal | 15 | Accept with the bonus token and reject without it |
| Ordinary target decisions | 135 | Keep the previous cache behavior |
| Target chooses EOG after a matching prefix | 135 | Keep the previous cache behavior |
| Truncated matches without EOG | 120 | Reject |
| Corrupted prefixes | 105 | Reject |
| Empty, invalid or stale state and incompatible replay settings | 90 | Reject |

The probe checks the order and contents of 390 cache-update messages and all 105 early-stop messages. The [build verifier](build.py) checks the release options, generated files, Ninja dependencies, object hashes and expected strings in `llama-server` and `check-kquants`.

## Full-model checks

The [driver](stop.py) runs Qwen3 4B Instruct 2507 Q4_K_M directly and with Qwen3 0.6B Q8_0 proposing up to one, two or four tokens. The models use mapped weights, three CPU workers on Linux CPUs 0, 2 and 4, one 2,048-token context and a 512-token microbatch. Each setting processes six uncached chat requests with greedy sampling, natural stops and a 16-token output limit. They cover arithmetic, a capital city, CPU caches, a library newsletter, the same city in one sentence and the original arithmetic question again. The repeat checks for stale state. Longer replies can reach the output limit.

The first five-question attempt stopped at the one-proposal control because it did not exercise a matching end token. We kept those questions and added a sentence about Paris immediately before the repeated arithmetic question. We selected that sentence from eight short development prompts to trigger the relevant sampler paths. All settings reran on the six questions. This is a regression test and cannot estimate how often the problem occurs in normal use.

The one-proposal control must exercise a terminal match with an undelivered bonus. The two- and four-proposal settings must each exercise an early match. For every delivered ID, including EOG, the driver compares all 151,936 pre-sampling FP32 scores by digest against direct generation on the same CPU path. It also compares prompt IDs, delivered IDs, text and stop reasons. Unused verification rows remain in the trace. The [collector](collect.py) independently reconstructs the target decisions and reconciles them with the proposal counts and cache updates.

The checks run once with AVX-512 VNNI available and once with AVX-512 and VNNI disabled on the same host. They measure correctness only.

## Verify offline

Run in the repository root with Python 3.11 or newer. Keep the earlier [chat protocol](../../avx512/q4-decode/four/gemv.py) and [target graph checker](../../grammar-qwen/forecast/serve/schema_protocol.py) in place. These commands need no weights or executable. Use `--complete` to require both reports and `--history` to verify the parent sources and replay the patch from Git history.

~~~bash
set -euo pipefail
d=results/desktop/draft-model/early-stop
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_stop.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat on Linux

Use the [desktop prerequisites](../../../../DESKTOP.md#linux-x86-64), an executable temporary directory, llama.cpp b13171 at `.deps/llama.cpp` and the original model files under `models/qwen3-4b` and `models/qwen3-0.6b`. The driver checks both GGUF hashes before running the models. Use an AVX-512 VNNI machine with logical CPUs 0, 2 and 4 available. A new build can have a different executable digest, so keep its own launch manifest and reports together.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/draft-model/early-stop"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum --quiet -c "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum --quiet -c "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 check-kquants llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{parent,source,after}.sha256 "$w/"
p="$w/launch.sha256"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cmd=(taskset -c 0,2,4 python3 -BuS "$d/stop.py")
args=(--source "$s" --pins "$p")
for action in prepare preflight; do
    "${cmd[@]}" "$action" "${args[@]}" --server-sha "$server"
done
python3 -BS "$d/build.py" "${args[@]}" >"$w/build.json"
for phase in check avx2; do
    run="$w/stop210-$phase"
    opts=()
    if [[ $phase == avx2 ]]; then opts=(--avx2); fi
    "${cmd[@]}" check "${args[@]}" "${opts[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/stop.py" audit --pins "$p" --out "$run.json" | cmp - "$run.log"
done
~~~
