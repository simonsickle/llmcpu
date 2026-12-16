# Four mapped Q5_K rows at once

[Results](summary.md) · [Statistics](captures.json) · [Build](build.json) · [Native checks](native.log) · [Source change](release.patch.gz)

In the [earlier five-bit measurements](../../../mapped-q5.md), AVX-512 VNNI helped more with prompt processing than with generation. This test changes single-token generation. The weights stay in the original GGUF.

## What changes

The ordinary AVX-512 loop unpacks one weight row at a time. The new code advances four row streams and shares one prepared activation across them. It adds the high bit from the extra Q5_K plane to each nibble. Four byte products have magnitude at most 15,872 in total. That bound lets the code interleave pairs of signed dot products in 16-bit lanes before applying the block scales. Each block’s minimum correction is summed as integers before conversion to FP32. Both split and fused minimum updates are available. The dispatcher follows the same rounding probe as the single-row kernel.

Set `LLMCPU_Q5_GEMV4=1` to try the new code in the measured build. It needs AVX-512 VNNI, a complete dense projection of one input, contiguous blocks and at least eight weight rows in the worker’s strip. A remainder of one to three rows uses the single-row kernel. Expert routing, wider inputs, padding and forced AVX2 retain their existing paths. A setting of `0` or an unset variable keeps the single-row path.

~~~sh
LLMCPU_Q5_GEMV4=1 python3 scripts/local.py qwen2.5-1.5b-q5 "What is a CPU cache?" \
    --weights mapped --threads 3 --ctx 2048 --steps 64
~~~

## What is measured

The [driver](gemv.py) reuses the [four-row protocol](../../q4-decode/four/gemv.py) and checks mapped Q5_K_M model hashes, the server, flags and affinity. Every server uses three workers on CPUs 0, 2 and 4. A fixed 16-token warm-up precedes the CPU cache question and library newsletter. Those requests generate 48 and 64 tokens with the normal end token ignored. Prompt caching is off. The lengths control the work. An answer can be cut short or continue past a normal stop.

The two diagnostic runs compare every committed score digest and delivered ID within each CPU path. AVX-512 VNNI must use the new code only in the enabled arm. The forced AVX2 run must never call it. The [native checks](native.py) compare a scalar implementation and the original prepared kernel, with guard pages, all four rounding modes, both contraction choices and 11 dispatch settings. The [graph checker](../../../../../tests/kquants.cpp) compares the computed outputs with the reference.

Timings use eight pairs, each with two fresh servers. The order is AB, BA, BA, AB, BA, AB, AB, BA. The two measured requests switch order each round. Tokenization, launch and warm-up are outside the measured intervals. Each timed request must reproduce the checked answer. The [collector](collect.py) recalculates the ratios independently from raw times and compares each archived transcript to its decoded record.

## Audit offline

Run these commands at the repository root with Python 3.11 or newer. The optional `--history` check needs the measured Git commit and applies and reverses the patch in a temporary directory. Add `--complete` to require all six captures.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q5-decode/four
(cd "$d" && sha256sum --quiet -c SHA256SUMS)
python3 -BS "$d/test_gemv.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py" --history
~~~

## Repeat on Linux

Use the [Linux build dependencies](../../../../../DESKTOP.md#linux-x86-64) and llama.cpp b13171 at `.deps/llama.cpp`. Download `danube3-0.5b-q5` and `qwen2.5-1.5b-q5` with `scripts/fetch_desktop.py`. Use an otherwise idle AVX-512 VNNI machine and a temporary directory where binaries can run. Keep local timings separate from the archived results. Compilers and build paths can change the executable hash.

~~~bash
set -euo pipefail
d=$PWD/results/desktop/avx512/q5-decode/four
w=$(mktemp -d)
s=$w/src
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
ninja -C "$s/build/linux" -j3 llama-server fit-screen check-kquants
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{parent,source,after,before}.sha256 "$w/"
gzip -dc "$d/release.patch.gz" >"$w/release.patch"
python3 -BS "$d/build.py" --source "$s" --files "$w" >"$w/build.json"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
p=$w/launch.sha256
cmd=(taskset -c 0,2,4 python3 -BuS "$d/gemv.py")
for phase in prepare preflight; do
    "${cmd[@]}" "$phase" --source "$s" --pins "$p" --server-sha "$server"
done
for phase in check avx2 time; do
    for key in danube q2; do
        label=$w/gemv301-$key
        action=$phase
        opt=()
        refs=()
        if [[ $phase == avx2 ]]; then action=check; opt=(--avx2); fi
        if [[ $phase == time ]]; then refs=(--proof "$label-check.json" --fallback "$label-avx2.json"); fi
        "${cmd[@]}" "$action" --source "$s" --pins "$p" --model "$key" "${opt[@]}" "${refs[@]}" \
            --out "$label-$phase.json" >"$label-$phase.log" 2>&1
        python3 -BS "$d/gemv.py" audit --pins "$p" --out "$label-$phase.json" \
            "${refs[@]}" | cmp - "$label-$phase.log"
    done
done
~~~
