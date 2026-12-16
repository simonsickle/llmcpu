# Earlier and longer JSON list proposals on Qwen

[Measurements](summary.md) · [Full statistics](captures.json) · [Launch hashes](launch.sha256) · [Native changes](../README.md)

The [controller](run.py) asks Qwen3 0.6B Q8_0 and Qwen2.5 1.5B Q4_K_M to write JSON on three Linux CPU workers. It uses greedy decoding, mapped weights, a 2,048-token context, a 512-token microbatch and no prompt cache. The server checks every proposed token using the target model and the active grammar.

| Setting | Proposal |
| --- | --- |
| direct | Ordinary constrained decoding |
| schema | Existing source proposals, up to 15 tokens |
| seed | One early guess of at most 15 tokens after the first opening quote |
| wide | Up to 63 tokens once the source forecast is aligned |
| both | Early guess and wider aligned groups |

The [protocol](schema_protocol.py) checks the 24 names from the [earlier study](../../../grammar-qwen.md), 36 lowercase labels, a city and count, reversed names and the 24 names with a limit of 27 tokens. A plain question before and after checks state reset. The AVX2 control disables AVX-512 and VNNI in the same executable. It compares direct, schema and both on the names, clipped list, reversed list and plain question.

For each CPU setting, a match requires the same inputs, generated IDs, answer text, stopping reason and digests of all 151,936 FP32 scores for each committed decision. Discarded rows after a rejected guess stay in the trace and their positions are checked. The widest batch includes its anchor token. The AVX2 comparison with automatic dispatch is reported separately. An answer can match direct decoding and still miss the requested values or formatting.

Only a list with correct values and one string per line qualifies for a timing total. Both proposals must contribute accepted tokens alone and together. If either list qualifies, the controller measures both and reports each separately. Four rounds place each drafting setting in each launch position once. Each pair occurs twice in each order. The clocks cover uncached requests on a running server after a warm-up. Timing omits score hashing and checks the original output and proposal sequence. Ratios compare each candidate with the existing schema setting. The total sums qualifying request times within each round before comparing. Stream gaps measure the wait between chunks.

## Check the archive

From the repository root with Linux and Python 3.11 or later, run the following without a model. The [collector](collect.py) checks the [server link](../../../avx512/prompt-attention/variants/schema108.json), the original JSON and console bytes, proof dependencies and all tables. Add `--complete` to require both models and all eligible timings.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/serve
python3 -BS "$d/test_protocol.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat on Linux

Use the [candidate source export](../README.md#verify-and-replay) as `s`. Provide the [pinned llama.cpp dependency and both GGUFs](../../../../../DESKTOP.md#linux-x86-64) under that export's `.deps` and `models` directories. Use an AVX-512 VNNI processor with Linux CPUs 0, 2 and 4 available. A new build gets its own manifest.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/serve
w=$(mktemp -d)
cmake -S "$s/src/desktop" -B "$s/build/linux" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DLLMCPU_TEST_AVX2_ONLY=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
ninja -C "$s/build/linux" -j3 llama-server
h=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
pins="$w/launch.sha256"
python3 -BS "$d/run.py" prepare --source "$s" --pins "$pins" --server-sha "$h"
python3 -BS "$d/run.py" preflight --source "$s" --pins "$pins"
for model in qwen3-0.6b qwen2.5-1.5b;do
    tag=q3
    if [[ $model == qwen2.5-1.5b ]];then tag=q2;fi
    base="$w/schema108-$tag"
    for step in proof avx2 time;do
        if [[ $step == time ]] && grep -Fxq 'Eligible []' "$base-proof.log";then continue;fi
        prior=()
        if [[ $step != proof ]];then prior=(--proof "$base-proof.json");fi
        out="$base-$step.json"
        taskset -c 0,2,4 python3 -BuS "$d/run.py" "$step" --model "$model" --source "$s" \
            --pins "$pins" --out "$out" "${prior[@]}" >"$base-$step.log" 2>&1
        python3 -BS "$d/run.py" audit --pins "$pins" --out "$out" "${prior[@]}" | cmp - "$base-$step.log"
    done
done
~~~
