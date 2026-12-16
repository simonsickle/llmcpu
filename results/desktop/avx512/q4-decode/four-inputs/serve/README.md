# Four simultaneous Qwen2.5 1.5B requests

[Server results](summary.md) · [Measurements](captures.json) · [Patch](release.patch.gz) · [Build](build.json)

Can three CPU workers finish four answers sooner by sharing Q4_K weights across requests? This study compares two kernels in one server executable with four active slots, mapped Qwen2.5 1.5B Instruct Q4_K_M weights and a 256-token context per slot. Its clocks cover requests to a running server. A separate command-line test would include starting the model and returning answers in order.

## Kernels

**A** uses the existing kernels. **B** sets `LLMCPU_Q4_FOUR=1` and `LLMCPU_Q4_RAW_BATCH=1` together. The [driver](four.py) sets both switches on the measured server after the launcher filters inherited settings. The [six edits](after.sha256) leave the batch client unchanged.

* On AVX-512 VNNI, only [split](../quad.inc) qualified in the [four-input projection test](../summary.md). It traverses four equal ranges of weight rows in parallel. For every row it shares the unpacked weights across all four inputs. It keeps the same integer bounds, FP32 reduction order and 1,216-byte activation panel per block as in that test.
* The new path requires a complete, contiguous dense Q4_K projection with four inputs. A strip must have at least eight rows, a multiple of four, and one to 121 blocks of 256 columns to fit the 144 KiB worker buffer. The dispatcher checks all score destinations for overlap with other outputs, descriptors, weights and inputs before storing. Packed, routed and reference work and a four-input remainder from a larger batch stay on existing paths.
* On AVX2 and 256-bit VNNI, B uses the [existing two-to-eight input kernels](../../../../avx2/q4-shared/two/README.md). The [collector](collect.py) replays the earlier [two-request clocks](../../../../avx2/q4-shared/two/summary.md) and the projection test before verifying this trial.

| Check | Timings | CPU controls | Expected marker on B |
| --- | --- | --- | --- |
| `check` | `time` | Automatic on this host | `llmcpu Q4_K four split AVX-512 VNNI` |
| `avx2` | `a2time` | `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` | `llmcpu Q4_K raw rows AVX2` |
| `vl` | `vltime` | `LLMCPU_AVX512=256` | `llmcpu Q4_K raw rows AVX-VNNI` |

A marker records first use during the process. It can include warm-up and cannot count individual projections. The 256-bit label describes the operation. A separate message identifies AVX-512VL encoding when used. All three configurations run on the same Linux CPU. A processor limited to AVX2 can have different compute and memory performance.

## Work and correctness

Each group of requests asks for a CPU cache explanation, a library newsletter, a count in words and a planting plan. The driver checks the rendered prompts against [earlier input IDs](../../../../batching/qwen25/two/README.md). They contain 49, 174, 46 and 38 tokens. Greedy sampling runs for 64 tokens per request with end-of-sequence stopping disabled. The fixed lengths allow repeatable overlap and can cut off answers or extend them past a natural stop.

Each check runs one serial reference followed by A and B. Both concurrent runs must match their own CPU path’s serial prompt IDs, generated IDs, text and stop reasons. For each of the 256 output positions the server hashes all 151,936 FP32 vocabulary scores before sampling. That covers 38,895,616 values per setting. The collector reconstructs slot ownership, positions and delivered tokens from the graph trace. It compares all score digests and reports serial agreement across CPU paths separately. These checks test reproducibility. They do not grade answer quality.

The [exact slot policy](../../../../../../src/desktop/slots.hpp) keeps the four prompt evaluations separate. They produce four first tokens, leaving 252 decisions. For *C* total target calls there are at most *C* − 4 decode calls. Each can supply at most three decisions unless it includes all four slots. At least max(0, 252 − 3 × (*C* − 4)) calls must therefore include all four slots. For example, 67 calls imply 63 full steps and 70 imply at least 54. Each concurrent group, including warm-up, must reach a lower bound of 48. Checks also count the exact number of calls at each width. Timed runs use the differences between successive server counters.

The [build verifier](build.py) checks compiler flags, dependencies and the linked functions and lookup tables in the Linux checker and server. It compares the four-input packer, original product and split product with the screened assembly. The [native tests](check.cpp) cover 686 protected cases with 80,016 scores per product and check dispatch on dense and routed graphs, including a restricted AVX2 build. The [transcript](native.log) records the switch settings and total graph checks.

## Timing and decision rule

Each timing series requires all three checks. Two resident servers share logical CPUs 0, 2 and 4, with three workers per server. One handles requests while the other stays idle. The driver checks idle process ticks. Each server processes one untimed group, then eight measured groups. Pair order is AB, BA, BA, AB, AB, BA, BA, AB. The list of questions rotates left by 0, 1, 2, 3, 2, 3, 0 and 1 places, respectively. Each question occupies each slot once per order. All timed answers must match the corresponding serial reference. Per-token diagnostics are off.

* **All complete** runs from simultaneous client release until the last stream closes. Combined throughput divides 256 output tokens by its median duration in seconds.
* **All first tokens** ends when each client has received at least one token.
* **Generation** runs from the latest first token to the latest last token. These events can belong to different clients. This interval can exclude early progress on faster streams.
* **Individual times** run from the client’s own submission through stream closure.

The clocks exclude server startup, model hashing, tokenization and warm-up. Hashing may warm the file cache. Each ratio divides A time by B time in a matched round. Above one favors B. Ties count as zero wins. The order columns give the median of each set of four ratios. Overall divides the sum of A times by the sum of B times.

**Eligibility for a separate command-line trial** is decided independently for each CPU path, using unrounded values. Across the eight pairs the median completion ratio must reach 1.03× and the median generation ratio must reach 1.05×. For **each** of these two intervals B must win at least six pairs, both order medians must exceed 1× and the overall ratio must exceed 1×. Every valid result is reported regardless of eligibility. Eight pairs on one model and one host cannot establish a general speedup.

## Replay without weights

Run from the repository root with Linux and Python 3.11 or newer. The earlier studies provide hash-checked code and data. Add `--complete` to require all six captures. With Git history available, add `--history` to check all [360 original files](parent.sha256) and reproduce the six edits from the source patch and the generator independently.

~~~bash
set -euo pipefail
d=results/desktop/avx512/q4-decode/four-inputs/serve
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_four.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat the trial on Linux

Use the [desktop prerequisites](../../../../../../DESKTOP.md#linux-x86-64), the packaged `models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf`, llama.cpp b13171 at `.deps/llama.cpp`, GNU Binutils and an idle AVX-512 VNNI machine with the indicated CPUs. Keep the source and assembly tools consistent with the [build receipt](build.json). Different assemblers can change the instruction hashes. Use an executable temporary directory. A separate launch manifest binds each new build to its own server.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/avx512/q4-decode/four-inputs/serve"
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
ninja -C "$s/build/linux" -j3 check-kquants llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
python3 -BS "$d/build.py" --files "$d" --source "$s" >"$w/build.json"
cp "$d"/{parent,source,before,after}.sha256 "$w/"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
p="$w/launch.sha256"
cmd=(taskset -c 0,2,4 python3 -BuS "$d/four.py")
args=(--source "$s" --pins "$p")
for action in prepare preflight; do
    "${cmd[@]}" "$action" "${args[@]}" --server-sha "$server"
done
for phase in check avx2 vl time a2time vltime; do
    run="$w/quad233-$phase"
    refs=()
    if [[ $phase == *time ]]; then
        refs=(--proof "$w/quad233-check.json" --fallback "$w/quad233-avx2.json" --vl "$w/quad233-vl.json")
    fi
    "${cmd[@]}" "$phase" "${args[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/four.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
python3 -BS - "$d" "$w" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0,sys.argv[1])
import collect

root = Path(sys.argv[2])
raw = {f.name:f.read_bytes() for f in root.glob("quad233-*.*")}
records = collect.replay(raw,(root/"launch.sha256").read_bytes())
for trial,cpu in collect.TIMED.items():
    record = records[trial]
    metrics = record["summary"]["metrics"]
    wall,body = (metrics[k]["comparisons"]["plain/tuned"]["paired"] for k in ("wall_ms","body_ms"))
    print(f"{collect.LABELS[cpu]}  completion {wall:.4f}×  generation {body:.4f}×  "
          f"eligible {record['evidence']['eligible']}")
PY
~~~
