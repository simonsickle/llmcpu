# Forecasting a JSON list on Qwen3 4B

[Results](summary.md) · [Per-round statistics](captures.json) · [Launcher and native change](release.patch.gz) · [Recorded build](build.json)

This experiment extends the [string-list predictor](../README.md) to Qwen3 4B Instruct 2507 Q4_K_M. The [schema](../../../../../tests/qwen/string-list.json) specifies an array of strings. The prompt supplies the names, order and formatting request. The predictor uses source text and accepted output to suggest tokens. The target model checks them against its own scores and the grammar. A rejection discards the rest of that proposal.

## Settings

All four settings use the original mapped GGUF, greedy generation, full vocabulary scoring, a 2,048-token context and a 512-token microbatch on three Linux workers pinned to logical CPUs 0, 2 and 4. Run the following from a checkout containing the measured change and a rebuilt CPU server. The example uses the 31-token limit.

~~~bash
prompt=$(python3 -BS -c 'import sys; sys.path.insert(0, "results/desktop/grammar-qwen/forecast/four"); import large; print(large.p.TASKS["list"][0])')
python3 scripts/local.py qwen3-4b "$prompt" --schema tests/qwen/string-list.json \
    --threads 3 --mask 0x15 --batch-threads 3 --batch-mask 0x15 \
    --ctx 2048 --steps 256 --ubatch-size 512 --schema-forecast --draft-tokens 31
~~~

Replace the two forecast options at the end of this command with the flags in the table to reproduce each setting.

| Setting | Flags | Proposal policy |
| --- | --- | --- |
| Direct | `--weights mapped` | Greedy decoding with the schema |
| Schema 15 | `--draft schema --draft-tokens 15 --weights mapped` | Ordinary schema and source predictions |
| Early 31 | `--schema-forecast --draft-tokens 31` | Early list prediction and up to 31 guesses once aligned |
| Early 63 | `--schema-forecast` | Early list prediction and the default limit of 63 |

## How the checks work

The [driver](large.py) uses the earlier [score protocol](../serve/schema_protocol.py) and [command recorder](../command/command.py). Each diagnostic asks a plain city question, requests the 24 supplied names in order, reverses eight names, cuts the first task off at 27 tokens and then repeats the city question. For each committed position, the verifier compares the full digest of 151,936 FP32 scores with direct generation on the same CPU path. It also checks every output ID, the text and the stop reason. The table counts the city question once because both replies must agree. The [collector](collect.py) reconstructs accepted rows independently of the proposal counters. Rows following a rejected token are excluded from the committed score count.

The automatic path requires AVX-512 VNNI. A second diagnostic disables AVX-512 and VNNI on the same machine. The expected JSON values include exact spelling and order. Strict grading also requires a natural stop and one quoted line per name. A matching answer can still earn a failing grade.

Timing requires both diagnostics to pass, a strict 24-name result on both CPU paths and accepted tokens from both early and wide predictions at each forecast limit on both paths. If that last eligibility check fails, the diagnostics are the complete result. The reverse and deliberately clipped tasks are controls and do not enter the timing decision.

Four rounds of fresh commands run in the following order when eligible. Each setting occupies every launch position once. Every pair runs twice in each order.

| Round | First | Second | Third | Fourth |
| ---: | --- | --- | --- | --- |
| 1 | Direct | Schema 15 | Early 63 | Early 31 |
| 2 | Schema 15 | Early 31 | Direct | Early 63 |
| 3 | Early 31 | Early 63 | Schema 15 | Direct |
| 4 | Early 63 | Direct | Early 31 | Schema 15 |

Only the 24-name list runs in this phase. Full score and delivered-ID tracing are off. The command report stays on to verify answers, token counts and proposal traces. First byte and process exit include Python, server startup and loading. The request timer begins with a running server. The maximum gap measures the longest wait between streamed chunks. Several tokens can arrive together. OS file caches can stay warm. This workload tests predictable formatting on one CPU host.

## Verify offline

Run from the repository root with Python 3.11 or newer. The checker reads the [base source digests](../../../batching/prefix-blocks/gpt-oss/layer-queue/source.sha256), the [archive helper](../../../batching/prefix-blocks/dense/partial/collect.py) and the earlier forecast protocols from this checkout. Offline fixtures use [older graph records](../stream/raw/) and synthetic clocks. They never count as Qwen3 4B measurements.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/four
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_large.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

Add `--complete` to require both diagnostics and, when eligible, the timing record. Add `--history` with the original Git history to verify all 357 parent files at the [recorded revision](base.txt), apply the archived change and regenerate the three modified files independently using [patch.py](patch.py).

## Repeat the comparison

Use the [Linux desktop prerequisites](../../../../../DESKTOP.md#linux-x86-64), the original Qwen3 4B model in `models/qwen3-4b`, llama.cpp b13171 in `.deps/llama.cpp` and an AVX-512 VNNI machine with CPUs 0, 2 and 4 available. The native fixture runs with optimized and undefined-behavior checks for all three supported aliases. A fresh executable digest can differ from the recorded one. Keep its reports together with its own launch manifest.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/grammar-qwen/forecast/four"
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
ninja -C "$s/build/linux" -j3 llama-server fit-screen
python3 -BS "$d/native.py" --source "$s" | cmp - "$d/native.log"
cp "$d"/{parent,source,after}.sha256 "$w/"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
p="$w/launch.sha256"
a=(--source "$s" --pins "$p")
f="$w/list159"
cmd=(taskset -c 0,2,4 python3 -BuS "$d/large.py")
"${cmd[@]}" prepare "${a[@]}" --server-sha "$server"
"${cmd[@]}" preflight "${a[@]}" --server-sha "$server"
"${cmd[@]}" check "${a[@]}" --out "$f-check.json" >"$f-check.log" 2>&1
"${cmd[@]}" check "${a[@]}" --avx2 --out "$f-avx2.json" >"$f-avx2.log" 2>&1
for k in check avx2;do
    "${cmd[@]}" audit --pins "$p" --out "$f-$k.json" | cmp - "$f-$k.log"
done
gate=$("${cmd[@]}" gate --pins "$p" --out "$f-check.json" --fallback "$f-avx2.json")
if [[ "$gate" == OPEN ]];then
    refs=(--proof "$f-check.json" --fallback "$f-avx2.json")
    "${cmd[@]}" time "${a[@]}" "${refs[@]}" --out "$f-time.json" >"$f-time.log" 2>&1
    "${cmd[@]}" audit --pins "$p" "${refs[@]}" --out "$f-time.json" | cmp - "$f-time.log"
fi
~~~
