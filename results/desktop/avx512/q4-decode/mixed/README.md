# Four combinations of AVX-512 decoding kernels

[Results](summary.md) · [Per-round data](captures.json) · [Combined source change](release.patch.gz) · [Build receipt](build.json)

A Q4_K_M model has both Q4_K and Q6_K tensors. This experiment separates the effect of decoding four Q4_K rows at a time from the effect of processing neighboring Q6_K rows together. It uses one Linux binary, the original mapped GGUFs for Qwen2.5 1.5B and Qwen3 4B, and three workers on logical CPUs 0, 2 and 4.

| Setting | Q4_K | Q6_K | Environment switches |
| --- | --- | --- | --- |
| A | Original | Original | Both unset |
| B | Four rows | Original | `LLMCPU_Q4_GEMV4=1` |
| C | Original | Four rows | `LLMCPU_Q6_GEMV=1` |
| D | Four rows | Four rows | `LLMCPU_Q4_GEMV4=1 LLMCPU_Q6_GEMV=1` |

The [Q4_K path](../four/README.md) shares activation work across rows. The [Q6_K assembly](kernel.inc) streams weights in row order, keeps four sets of floating-point lanes and shares their horizontal reduction. The [Q6_K hook](patch.py) works inside GGML’s existing allocation of output rows to workers. GGML still quantizes the activation and applies the output scale. Each path requires a single dense input, the supported weight layout and AVX-512 VNNI. Leftover rows use the existing single-row operations.

## Correctness

The four settings run independently. Every setting must reproduce the original [Q4_K control](../four/summary.md) under the same CPU dispatch, including prompt IDs, generated tokens, text, stops, score digests and work counters. The automatic run must report each selected kernel. The shorter AVX2 run must report neither new kernel. The [driver](gemv.py) uses the same request and score checks as the [earlier driver](../four/gemv.py).

The [Q6_K native test](native.py) compares signed byte combinations, guarded output arrays and complete GGML graphs. It also checks invalid switches, stock dispatch and restricted CPU modes. The [original Q4_K dispatcher test](../four/native.py) runs again on this combined binary. The archived transcripts cover [Q6_K](native.log) and [Q4_K](q4.log). These comparisons test equivalence to the original output. They do not grade the answers.

## Timing

Timing requires both score checks. Each launch uses a fresh server with one 2,048-token slot, no draft and no prompt reuse. The driver applies the chat template and tokenizes each question before sending IDs to the completion endpoint. The checks compare every response with the automatic score run. The clocks omit startup, tokenization, full vocabulary traces and an arithmetic warm-up that must answer 4 and stop naturally.

Each server answers a CPU cache question (48 generated tokens) and prepares a library newsletter update (64). The timed outputs ignore EOS and can end mid-sentence. The order of the questions reverses in even rounds. Eight rounds of four launches run in this order.

~~~
ABDC  BCAD  CDBA  DACB  DACB  CDBA  BCAD  ABDC
~~~

Each setting takes each launch position twice. Every pair of settings runs in each relative order four times. The [collector](collect.py) rebuilds all six pair comparisons for each interval directly from the records. Combined times sum the two requests within the same launch before calculating ratios and medians.

* First to last token measures 47 or 63 delivery intervals after the first token of each answer.
* Complete request time starts at HTTP submission and runs to the end of the stream.
* Time to first token starts at submission and ends at the first token.
* Server prompt and decode times come from the engine.

Time ratios divide the left setting's elapsed time by the right setting's time within a round. Above one favors the right setting. The order columns split those ratios by which setting ran first. Overall divides total times across the eight rounds. These comparisons concern one machine and worker count. They include no GPU measurements.

## Check offline

From the project root on Linux with Python 3.11 or newer, use these commands. Keep the [earlier archive](../four/) in place. No model or executable is required. Add `--complete` to require all six captures.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/mixed
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/test_gemv.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

The [build checker](build.py) extends the [earlier receipt](../four/build.py) with the generated matrix code, its compiler command and the compiled object. With the [base revision](base.txt) available locally, add `--history` to check all [352 source inputs](parent.sha256) and apply the combined patch in a temporary directory. A separate check independently generates the [Q4_K](../four/patch.py) and [Q6_K](patch.py) changes in both orders. Each must produce the same [nine files](after.sha256).

## Run a new comparison

Use the [Linux desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), llama.cpp b13171 checked out at `.deps/llama.cpp`, the two GGUFs under `models` and a host with AVX-512 VNNI. The example uses Bash. Generated paths, tool versions and executable digests can differ. Keep a separate directory and launch manifest for each build.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/mixed"
w=$(mktemp -d)
s="$w/src"
mkdir -p "$s/.deps"
git archive "$(cat "$d/base.txt")" src scripts tests examples Makefile llmcpu.ps1 | tar -x -C "$s"
ln -s "$PWD/.deps/llama.cpp" "$s/.deps/llama.cpp"
ln -s "$PWD/models" "$s/models"
(cd "$s" && sha256sum -c --quiet "$d/parent.sha256")
gzip -dc "$d/release.patch.gz" | git -C "$s" apply --no-index --whitespace=error-all -
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 check-kquants llama-server
python3 -BS "$d/../four/native.py" --source "$s" | cmp - "$d/q4.log"
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
cp "$d"/{parent,source,before,after}.sha256 "$w/"
python3 -BS "$d/gemv.py" prepare --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
python3 -BS "$d/gemv.py" preflight --source "$s" --server-sha "$server" --pins "$w/launch.sha256"
for tag in q2 q3; do
    args=(--model "$tag" --source "$s" --pins "$w/launch.sha256")
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/gemv.py")
    f="$w/gemv134-$tag"
    "${cmd[@]}" check "${args[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${args[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    python3 -BS "$d/gemv.py" audit --pins "$w/launch.sha256" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
done
~~~
