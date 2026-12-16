# Two questions about a Markdown document

These checks run [the ordinary chat command](../../../../scripts/local.py) twice per question and weight layout. The second process sets `LLMCPU_KV512=1`. Both load the same Qwen3 0.6B Q8_0 GGUF and use [the RowForecast article](../../row-forecast.md) as the reference. Each starts with an empty cache. The launcher reported **zero paired attention markers in every control and one in every enabled process**. That marker records the first selection. It does not count subsequent calls.

| Question | Prompt IDs | Generated IDs | Finish | Mapped | Repacked |
| --- | ---: | ---: | --- | --- | --- |
| Which options enable RowForecast? | 3,265 | 96 | Limit | [Pair](raw/kvchat70-mapped.json) | [Pair](raw/kvchat70-repack.json) |
| What are the first three input fields? | 3,268 | 19 | Natural | [Pair](raw/kvnatural72-mapped.json) | [Pair](raw/kvnatural72-repack.json) |

Both paths produced identical output bytes within each pair. The first answer mentions both flags but incorrectly describes `LLMCPU_SOURCE=0` as an enabling option. That variable restores the earlier predictor. The second answer names oak, ash and birch correctly, with extra prose despite the requested format. These are output checks. See the separate [server experiment](../server/summary.md) for paired timings and full-vocabulary score comparisons.

The [kernel](../../../../src/desktop/kv512.inc) and [tests](../../../../tests/paired_attention.inc) were built in the same Linux Release tree as the original server. The linked server matched the measured executable byte for byte. The [ordinary](raw/ungrouped.log), [enabled](raw/enabled.log) and [AVX2-restricted](raw/restricted.log) native checker logs cover the same 33 adversarial partial results. The enabled run dispatched 12 cases to AVX-512. The other two dispatched none.

## Replay on Linux

The checker requires Python 3.11 or newer. Run these checks from the repository root. The first three commands need no weights. The verifier reconstructs the second driver from the first by changing the question and the output limit. It checks both driver hashes against the original captures.

~~~bash
d=results/desktop/kv-wide/chat
work=$(mktemp -d)
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/verify.py" --history . --write-natural "$work/natural.py"
~~~

For fresh requests, use a build of the release with Qwen3 0.6B Q8_0 installed. The process must have access to CPUs 0, 2 and 4. The tests pin the model and document hashes. They record the local launcher source and binary identities. The console includes incidental timings, which are excluded from the result files.

~~~bash
set -eu
sha=$(sha256sum build/linux/bin/llama-server | cut -d' ' -f1)
for driver in "$d/chat.py" "$work/natural.py"
do
    for layout in mapped repack
    do
        TMPDIR="$work" taskset -c 0,2,4 python3 -BuS "$driver" --weights "$layout" \
          --server-sha "$sha" --out "$work/$(basename "$driver")-$layout.json"
    done
done
~~~
