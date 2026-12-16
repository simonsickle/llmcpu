# Choosing how many JSON guesses to verify together

[Measurements](summary.md) · [All statistics](captures.json) · [Launch hashes](launch.sha256)

The [fresh command comparison](../command/summary.md) found that larger batches could finish a list sooner but leave longer pauses between chunks. This experiment tries a middle setting on Qwen3 0.6B Q8_0 and Qwen2.5 1.5B Q4_K_M. It uses the [same server](../fence/link.json), mapped weights, full vocabulary scoring, three Linux workers and a 2,048-token context.

| Setting | Early list guess | Longer aligned guesses | Maximum guesses |
| --- | --- | --- | ---: |
| 15 | Off | Off | 15 |
| Early 15 | On | Off | 15 |
| Early 31 | On | On | 31 |
| Early 63 | On | On | 63 |

The [driver](stream.py) sets the proposal limit corresponding to `--draft-tokens`. The cap also applies to literal grammar predictions. The target model makes the final decision at every position. Verification can process one extra position beyond the guess count.

## What the checks measure

The [original protocol](../serve/schema_protocol.py) checks the same 24 names, 36 labels, one object, a reversed list and an output clipped to 27 tokens. A plain question before and after checks state reset. Within each CPU setting, every draft mode must reproduce the direct response, including the delivered IDs, text, stop reason and SHA-256 of every committed vector of 151,936 FP32 scores. Value and line checks grade the answer separately.

The automatic checks also replay unchanged settings against [the earlier fence study](../fence/serve/summary.md). The AVX2 control disables AVX-512 and VNNI, drops Early 15 and tests the names, clipped list, reversed list and plain question. It checks against the earlier Qwen2.5 control and the [original Qwen3 control](../serve/summary.md), and requires the same token and score trajectories as automatic dispatch.

Only correctly formatted lists that accept early guesses in every early mode and longer guesses at both larger limits qualify for the timing total. Both limits must be reached. Four rotations put each setting in each position once. Timing checks the original output and proposal sequence without collecting vocabulary scores. Each interval covers a request on a running server after a warm-up, with prompt reuse off. The total sums eligible request times within each rotation. Startup and first-token delay are separate from pauses between chunks.

## Verify offline

Run from the project root on Linux with Python 3.11 or later. The [collector](collect.py) replays reports and transcripts with the [earlier archive code](../serve/collect.py). Add `--complete` to require all proofs, AVX2 controls and eligible timings.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/stream
python3 -BS "$d/test_stream.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat with the original executable

Use the [source export](../fence/README.md) as `s` with the original executable at `$s/build/linux/bin/llama-server` and the original GGUFs in `$s/models`. The comparison requires the recorded binary hash. Rebuilding in a different path can change it. Use an AVX-512 VNNI machine with Linux CPUs 0, 2 and 4 available.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast/stream
w=$(mktemp -d)
pins="$w/launch.sha256"
h=$(sha256sum "$s/build/linux/bin/llama-server" | cut -c1-64)
python3 -BS "$d/stream.py" prepare --source "$s" --pins "$pins" --server-sha "$h"
cmp "$pins" "$d/launch.sha256"
for model in qwen3-0.6b qwen2.5-1.5b; do
    tag=q3
    if [[ $model == qwen2.5-1.5b ]]; then tag=q2; fi
    base="$w/stream118-$tag"
    for step in proof avx2 time; do
        if [[ $step == time ]] && grep -Fxq 'Eligible []' "$base-proof.log"; then continue; fi
        extra=()
        if [[ $step != proof ]]; then extra=(--proof "$base-proof.json"); fi
        out="$base-$step.json"
        taskset -c 0,2,4 python3 -BuS "$d/stream.py" "$step" --source "$s" --model "$model" \
            --pins "$pins" --out "$out" "${extra[@]}" >"$base-$step.log" 2>&1
        python3 -BS "$d/stream.py" audit --pins "$pins" --out "$out" "${extra[@]}" | cmp - "$base-$step.log"
    done
done
~~~
