# Check Granite expert rows on your own CPU

[Recorded decisions](summary.md) · [Confirmation script](../../../../scripts/confirm_granite.py) · [Linux server rebuild](../two/model/rebuild/README.md)

These runs use Granite 3.0 1B A400M Instruct Q4_K_M on an AMD EPYC 9V74 Linux VM with AVX-512 VNNI. Each comparison changes only `LLMCPU_GRANITE_ROWS`. It keeps the worker count, weight layout, CPU allowance, server binary and GGUF fixed. Changing a layout or worker count can change an answer. The recommendations apply to the measured requests on that computer.

## Run locally

Use the [desktop build](../../../../DESKTOP.md#linux-x86-64) and fetch `granite-moe` first. On an idle computer run one check at a time. On Windows use `python` in place of `python3`.

~~~sh
python3 scripts/confirm_granite.py --threads 3 --weights mapped --out local-runs/my-granite.json
~~~

Choose two, three or four workers and either `mapped` or `repack`. Use a fresh output path for each run. A passing check prints a launch command for both Linux and Windows. The check leaves defaults unchanged.

## What counts

Each of six pairs starts two fresh servers. The usual schedule goes first in odd rounds. The order reverses in even rounds. The three warm inputs of 32, 128 and 509 token IDs rotate so that each input occupies each position once per launch order. Every timed completion generates 32 tokens greedily in a 1,024-token context. Two four-token probes bracket these requests. Startup, probes and pauses between requests are excluded from reported performance.

The [worker sampler](../../../../scripts/tune_workers.py) checks streamed IDs against the server delivery trace. The confirmation also checks every prompt, answer and text digest across both arms and repeated requests at each setting. The rows arm must show the mapped Q4_K or repacked Q4_Kx8 Granite marker and Q6_K, all with AVX-512 VNNI. This comparison checks delivered answers. The [separate model studies](../model/README.md) include full score comparisons.

A recommendation needs four or more wall-time wins out of six, with median paired speedup greater than one plus the larger of 3% and the median absolute deviation. Both launch orders must improve wall time and time after the first token. A slowdown over 3% in a checked phase, or in any input's wall or after-first time, blocks a recommendation.

## Reproduce this schedule

The Linux runs used `taskset -c 0,2` with two workers, `taskset -c 0,2,4` with three and `taskset -c 0-4` with four. The masks limit the CPU pool available to each process. Individual workers can move within that pool. The one-pair compatibility runs use `--rounds 1 --steps 12`. They contribute no timing samples to the summary.

~~~bash
set -euo pipefail
out=$(mktemp -d)
for n in 2 3 4
do
    case "$n" in
        2) cpus=0,2 ;;
        3) cpus=0,2,4 ;;
        4) cpus=0-4 ;;
    esac
    for layout in mapped repack
    do
        name="$out/confirm58-pairs-$n-$layout"
        taskset -c "$cpus" python3 -BuS scripts/confirm_granite.py --threads "$n" \
            --weights "$layout" --out "$name.json" > "$name.log" 2>&1
    done
done
~~~

## Audit the archive

Run from the repository root with Python 3.11 or later. These commands read the reports and logs without a model or native program. The [independent checker](check.py) reuses [worker report checks](../../../../scripts/audit_tune_workers.py), verifies the recorded CPU and binary identities, and recomputes the order, statistics, decisions, console output and summary. The archive contains hashes of the answers. Reproducing the actual tokens requires a live run.

~~~bash
d=results/desktop/granite-routing/confirm
python3 -BS "$d/check.py"
python3 -BS "$d/test_check.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Add `--complete` to require all three compatibility and six full reports. The optional `--source .` compares [the recorded file hashes](sources.sha256) with the original checkout. Use `--server build/linux/bin/llama-server` only with the original executable. A new build can have different hashes. To append original reports as they arrive, pass `--add` followed by their JSON files with matching logs alongside. Existing captures cannot be replaced.
