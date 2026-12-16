# When the attention kernels stay idle

[Parent comparison](../summary.md) · [3 workers](short-3.json) · [4 workers](short-4.json) · [Driver](short.py)

This follow-up isolates the 26-token question about the capital of France. Each answer must be `Paris` followed by a newline. Each worker count uses 16 fresh pairs. The order AB, BA, BA, AB repeats four times. A forces `--plain-ops`. B leaves automatic selection on. There are no interleaved article requests. The [diagnostics](../README.md) validate both normal CPU dispatch and the AVX2 fallback before timing. Both extra attention kernels stay off at this length.

| Workers | Interval | Plain ms | Automatic ms | Paired A/B | B wins | AB | BA | Total A/B |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | First byte | 604.18 | 800.94 | 0.861× | 4/16 | 0.883× | 0.861× | 1.004× |
| 3 | Exit | 817.39 | 962.19 | 0.848× | 6/16 | 0.891× | 0.840× | 1.015× |
| 4 | First byte | 628.33 | 544.60 | 1.040× | 9/16 | 1.237× | 0.978× | 1.097× |
| 4 | Exit | 732.19 | 651.28 | 1.038× | 9/16 | 1.108× | 0.965× | 1.049× |

The table shows separate medians, the median of paired ratios, the split by order and the ratio of summed times. Above one favors automatic selection. On three workers the typical pair favored plain chat even though total time to first text was close. Two plain launches reported 1.60 and 1.79 seconds just for loading. On four workers the sign of the median first-byte result depended on launch order. There is no consistent short-prompt speedup here.

All 64 processes returned the same answer. Loading accounted for 70.3% and 68.0% of summed time to first text on three and four workers respectively. Each command incurred 148,728–149,205 minor page faults, zero major faults and zero block input operations. The counters cover the whole command. They cannot identify the cause of a particular delay.

## How to read the times

The first byte and exit clocks include Python, server launch, loading and processing. Exit includes shutdown too. The launcher reports loading through readiness and the delay from the chat call to visible text, rounded to 10 ms. These intervals omit interpreter startup and shutdown. The `repack` label names the selected loading policy. It permits tensor repacking when the runtime has a suitable layout. It does not imply the x86 runtime rewrites Q8_0 tensors.

Each raw record includes child process CPU time, page faults, block input operations and voluntary and involuntary context switches from Linux `getrusage`. CPU time sums work across threads. It can exceed elapsed time. The model is read to check its hash before each set of 32 launches. Its file pages may stay in memory.

## Verify offline on Linux

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/automatic
(cd "$d" && sha256sum -c --quiet SHA256SUMS)
cd "$d/short"
sha256sum -c SHA256SUMS
python3 -BS test_short.py -v
for n in 3 4; do
    python3 -BS short.py audit "$n" | cmp - "short-$n.log"
done
~~~

To repeat on Linux, first follow the [parent build and diagnostic instructions](../README.md#repeat-on-linux). Keep `d`, `w` and `s` set as shown there, and use new output names.

~~~bash
set -euo pipefail
for n in 3 4; do
    cpus=0,2,4
    if [[ $n == 4 ]]; then cpus=0,1,2,4; fi
    f="$w/short-$n"
    taskset -c "$cpus" python3 -BuS "$d/short/short.py" time "$n" --refs "$w" \
        --source "$s" --out "$f.json" >"$f.log" 2>&1
    python3 -BS "$d/short/short.py" audit "$n" --refs "$w" --out "$f.json" | cmp - "$f.log"
done
~~~
