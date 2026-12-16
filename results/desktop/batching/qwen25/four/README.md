# Four Qwen2.5 requests on three CPU workers

[Command results](summary.md) · [Measurements](captures.json) · [Inputs](cases.py) · [Launcher patch](release.patch.gz)

On a running server, sharing Q4_K weights reduced the median time to finish [four simultaneous requests](../../../avx512/q4-decode/four-inputs/serve/summary.md) on each CPU path. Does that benefit survive startup, natural stopping and delivery in input order? This test also compares four slots with the [tuned two-slot command](../two/summary.md).

## Try the four-slot command

Use the [Linux setup](../../../../../DESKTOP.md#linux-x86-64), the Qwen2.5 1.5B Instruct Q4_K_M download and the [client changes](patch.py) in this study. The reproduction steps below apply those changes to a private source copy. With the updated client, run from the project root.

~~~bash
d=results/desktop/batching/qwen25/four
python3 -BS "$d/cases.py" balanced |
    python3 -BS scripts/batch_prompts.py qwen2.5-1.5b --slots 4 --ctx 256 \
        --weights mapped --threads 3 --mask 0x15 --steps 64 --tuned-ops
~~~

Use `mixed` instead of `balanced` to try shorter replies. The mask selects logical CPUs 0, 2 and 4. Choose a mask suitable for your machine. Each slot has 256 context positions and its own prompt. All slots share the mapped model and the three workers.

| Setting | Arguments to select it | What the comparison measures |
| --- | --- | --- |
| A | `--slots 1` | Serial reference |
| B | `--slots 2 --tuned-ops` | Earlier tuned command |
| C | `--slots 4` | Four slots with ordinary kernels |
| D | `--slots 4 --tuned-ops` | Four slots with shared Q4_K kernels |

C/D isolates the effect of tuning with four slots. B/D compares the two tuned commands. A/D includes both concurrency and tuning.

## Kernel selection

When the [batch client](../../../../../scripts/batch_prompts.py) starts the server, the [launcher](../../../../../scripts/local.py) clears inherited operator settings before requesting the kernels. Both tuned commands set `LLMCPU_Q4_TWO=split` and `LLMCPU_Q4_RAW_BATCH=1`. D also sets `LLMCPU_Q4_FOUR=1`.

* On AVX-512 VNNI, D can share a weight block across four active inputs or use the existing two-input kernel when only two inputs remain.
* On AVX2 and 256-bit VNNI, B can share unpacked weight rows across two inputs. D can do so across two, three or four inputs.

D can print `qwen2.5-1.5b Grouped Q4_K ran on AVX-512 VNNI.` on standard error. This requires evidence of grouped generation and a matching kernel marker during the process. A marker alone cannot establish which requests shared a matrix product. A short queue can also produce `qwen2.5-1.5b Grouped Q4_K was not observed.`

| Check | Timing | CPU controls | Dispatch label |
| --- | --- | --- | --- |
| `check` | `time` | Automatic | AVX-512 VNNI |
| `avx2` | `a2time` | `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` | AVX2 |
| `vl` | `vltime` | `LLMCPU_AVX512=256` | AVX-VNNI |

All three configurations use the same Linux AMD EPYC 9V74. The 256-bit path uses AVX-512VL here. Compare settings within one CPU path. These runs do not measure a separate AVX2-only machine.

The [collector](collect.py) replays the [server trial](../../../avx512/q4-decode/four-inputs/serve/README.md#timing-and-decision-rule) to verify that each CPU path met its selection rule. The [three edits](after.sha256) affect Python code and tests. The [server executable](build.json) is the same one used in the server trial. The [build verifier](build.py) checks dependencies, instructions and tables. The [native controls](native.py) test all eight combinations of the switches on three CPU paths and 12 additional controls. Their [transcript](native.log) covers 1,296 GGML graph comparisons against stock. The checker also exercises complete two-input and four-input strips directly.

## Accuracy and overlap

Both queues use greedy chat generation with natural stopping. The [workload builder](cases.py) reads the earlier prompts and reference data from hash-checked records.

* **Balanced** asks for a CPU cache explanation, a library newsletter, a count in words and a planting plan. The [server trial](../../../avx512/q4-decode/four-inputs/serve/summary.md) processed 307 prompt tokens and forced 64 outputs per request. Here 64 is a limit. Any answer can finish earlier.
* **Mixed** has eight requests with limits of 32, 11, 32, 13, 32, 8, 32 and 7 tokens. The [earlier command](../two/summary.md#agreement-with-one-slot) processed 323 prompt tokens and generated 48 tokens including four end tokens.

For each CPU path the [driver](serve.py) runs all four settings on both queues. It checks the unmodified server arguments and environment before enabling diagnostic counters, token IDs and score hashes. B, C and D must reproduce A's prompt IDs, generated IDs, output bytes, stop reasons and digests of all 151,936 FP32 scores per sampled token. Differences from earlier records are reported separately. Reproducing the same capped answers checks agreement only. A response can end mid-sentence.

The collector reconstructs slot ownership and counts how many inputs shared each generation call after the initial prompts. On the balanced queue, C and D must each have at least 48 calls with four inputs. B must group at least one pair on both queues. On the mixed queue D can have too little overlap to use a grouped kernel.

## Whole-command timing

A timing series requires all three score checks. Each CPU path runs eight rounds of both queues and all four settings, for 64 fresh commands. The order is `ABDC BCAD CDBA DACB DACB CDBA BCAD ABDC`. Balanced runs first on odd rounds, mixed first on even rounds. Every setting occupies each launch position twice. Every pair runs in each relative order four times.

The parent prepares standard input before timing. The timer starts immediately before launching Python. It records arrival of the first and last complete JSON lines and process exit. Several lines in one read share a timestamp. Output is ordered, so an earlier slow request can delay a later answer. The complete interval includes startup, prompt processing, generation, output and shutdown. Hashing the model beforehand can warm the file cache. Timed commands run without diagnostic probes and must emit the same output bytes as the corresponding serial check.

### Recommendation rule

For each CPU path, divide process durations within each round. A ratio above one favors the setting on the right. Ties earn no wins. Recommend D on that path only when all of these conditions hold.

* On balanced, the median C/D ratio reaches 1.03× and D wins at least five of eight rounds.
* On balanced, C/D exceeds 1× both when C precedes D and when D precedes C, using the median of each group. Dividing the sum of C times by the sum of D times must also give more than 1×.
* On balanced, both median A/D and B/D ratios reach 1×.
* On mixed, the median C/D ratio reaches 0.97×.

The collector uses unrounded timestamps for these decisions and retains results even when a condition fails. The rule covers total queue time. Check the first-answer measurements separately if that wait matters more.

## Replay without weights

Run from the repository root on Linux with Python 3.11 or newer. Keep the earlier studies in this checkout. Add `--complete` to the last command to require all six captures. With Git history available, `--history` also checks the [360 original files](parent.sha256) and reproduces the patch from the [parent revision](base.txt).

~~~bash
set -euo pipefail
d=results/desktop/batching/qwen25/four
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_cases.py"
python3 -BS "$d/test_serve.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat the trial on Linux

Use the packaged `models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf`, llama.cpp b13171 at `.deps/llama.cpp`, GNU Binutils and an idle AVX-512 VNNI host with the indicated CPUs. Use an executable temporary directory and tools consistent with the [build receipt](build.json). Different assemblers can change instruction hashes. This creates a fresh executable and [launch manifest](launch.sha256) for your run. The new reports stay in the temporary directory.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/qwen25/four"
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
cmd=(taskset -c 0,2,4 python3 -BuS "$d/serve.py")
args=(--source "$s" --pins "$p")
for action in prepare preflight; do
    "${cmd[@]}" "$action" "${args[@]}" --server-sha "$server"
done
for phase in check avx2 vl time a2time vltime; do
    run="$w/multi249-$phase"
    refs=()
    if [[ $phase == *time ]]; then
        refs=(--proof "$w/multi249-check.json" --fallback "$w/multi249-avx2.json" --vl "$w/multi249-vl.json")
    fi
    "${cmd[@]}" "$phase" "${args[@]}" "${refs[@]}" --out "$run.json" >"$run.log" 2>&1
    python3 -BS "$d/serve.py" audit --pins "$p" --out "$run.json" "${refs[@]}" | cmp - "$run.log"
done
python3 -BS - "$d" "$w" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
import collect

work = Path(sys.argv[2])
raw = {p.name: p.read_bytes() for p in work.glob("multi249-*.*")}
records = collect.replay(raw, (work / "launch.sha256").read_bytes())
for phase in ("time", "a2time", "vltime"):
    print(phase, "eligible", records[phase]["evidence"]["eligible"])
    for queue in ("balanced", "mixed"):
        times = records[phase]["summary"][queue]["whole_ms"]["comparisons"]
        print(phase, queue, "B/D", round(times["two/tuned"]["paired"], 4),
              "C/D", round(times["plain/tuned"]["paired"], 4))
PY
printf 'Reports saved in %s\n' "$w"
~~~
