# Linux workers sharing too few CPUs

**Keep the pool small enough to run all its workers at once.** In this test two workers on two CPUs answered in about 44 ms. Adding a third worker made every layer wait for a time slice. The original spinning barrier then took over 12 seconds per request. Sleeping at the barrier recovered most of that lost time. Two workers remained faster.

## Test conditions

This is a deliberately oversubscribed stress test. It measures scheduling stalls and cannot predict a general increase in model throughput. All runs used the same AMD EPYC 9V74 Linux VM, the same release binary with AVX-512 VNNI, and the same two logical CPUs. The VM normally allows five logical CPUs under a four-CPU quota. `taskset` restricted each server and client to CPUs 0 and 2. Mask runs also supplied the same set to the inference pools. Inherited runs relied on the operating system alone.

Each setting started a fresh SmolLM2 135M server with repacked weights. It first generated three warm-up tokens. The timed request sent eight input IDs and generated four output IDs greedily without prompt reuse. The [runner](../../scripts/bench_barrier.py) checked each server's delivery trace, the warm-up prefix and every output ID. It checked the CPU sets reported by Linux for live server threads after the timed request. All input and output hashes matched across the 36 measured requests.

The three settings rotated through every launch position. Times are medians of three runs. Wall time measures the request including client and server overhead. CPU time comes from user and kernel ticks summed over the server's threads, with 10 ms resolution here. Startup and warm-up are excluded.

| Affinity | Workers | Spin ms | Sleep ms | Automatic ms | Spin CPU s | Automatic CPU s |
|---|---:|---:|---:|---:|---:|---:|
| [Mask](linux-waits/barrier-2.json) | 2 | 41.6 | 69.5 | 43.8 | 0.08 | 0.08 |
| [Mask](linux-waits/barrier-3.json) | 3 | 12,207.4 | 78.8 | 83.3 | 24.31 | 0.11 |
| [Inherited](linux-waits/barrier-inherit2.json) | 2 | 44.0 | 67.5 | 44.2 | 0.08 | 0.08 |
| [Inherited](linux-waits/barrier-inherit3.json) | 3 | 12,448.9 | 79.7 | 91.8 | 24.80 | 0.13 |

With two workers, automatic and spin use the same barrier. Forcing sleep there slowed both runs. With three workers, automatic and sleep use the same barrier. Differences between the two columns in each of those pairs show timing variability.

## When Linux narrows a shared mask

Linux can silently drop unavailable CPUs from a request. In this follow-up we asked for CPUs 0, 2 and 5. This VM has no CPU 5. Both the startup trace and the task affinity checks showed that only 0 and 2 were available. We used the same model and prompt as above. All 18 measured output sequences matched the previous 36.

| Workers | Spin ms | Sleep ms | Automatic ms | Spin CPU s | Automatic CPU s |
|---|---:|---:|---:|---:|---:|
| [2](linux-waits/clipped-2.json) | 39.9 | 73.0 | 29.7 | 0.07 | 0.06 |
| [3](linux-waits/clipped-3.json) | 12,305.2 | 83.8 | 67.3 | 24.46 | 0.09 |

A count of requested CPUs alone would leave three workers spinning on two CPUs. Checking the applied mask avoided that stall. Two workers still completed the same request sooner. The test used a development build that also included unrelated opt-in kernels. Each row compares three settings of the same binary.

To reproduce, select two available CPU IDs and run the following from the repository root. The benchmark adds one CPU above the highest possible ID reported by Linux, if it fits the ggml mask.

```sh
for n in 2 3; do
    taskset -c 0,2 python3 scripts/bench_barrier.py smollm2-135m --clipped \
      --threads "$n" --rounds 3 --out "local-runs/clipped-$n.json"
done
```

## How the pool decides

The [launcher](../../scripts/local.py) already caps its automatic worker counts on Linux. Explicit worker counts remain available. When a CPU pool has more configured workers than available logical CPUs, the [Linux barrier](../../src/desktop/sync_linux.h) lets a waiting worker give up its time slice. An empty mask uses the creating thread's affinity at pool creation.

A shared mask can also widen an inherited affinity. When it includes CPUs outside that inherited set, the first secondary worker reports the count after [Linux applies the mask](https://man7.org/linux/man-pages/man3/pthread_setaffinity_np.3.html). The pool makes this check once during startup. A failed binding keeps the original barrier. Strict per-worker pinning uses the requested count because a single worker's mask represents only its own CPU. Changes after pool creation can escape detection. Other busy processes, simultaneous multithreading and CPU quotas alone do not trigger this mode.

The last worker advances a generation counter and wakes parked workers. Each waiter checks the counter after every wake, including interrupted system calls. A timeout covers configurations that allow waiting but deny a wake. The [standalone stress test](../../tests/sync_linux.c) checks publication of completed work, counter wrap, changes in team size and syscall failures.

The automatic policy runs in the bundled Linux CPU build with `LLMCPU_STOCK=0` and `LLMCPU_SYNC` unset. This is the CPU launcher's normal environment. Existing explicit settings take priority. Use `LLMCPU_SYNC=0` to keep GGML's original barrier, or `LLMCPU_SYNC=4 LLMCPU_SYNC_SPINS=0` to request immediate sleep. Manual mode 4 allows 1,024 spin iterations by default and accepts limits from 0 through 65,536. Stock, Windows, OpenMP and thread sanitizer builds keep their prior behavior.

## Numerical checks

With three workers on two CPUs, the automatic barrier matched the [independent reference scores](mapped-q4/verified) at 456 positions per model. These checks used the original GGUF layout, which differs from the repacked timing test. All **128,702,808 FP32 scores**, input IDs and top tokens matched across [SmolLM2](linux-waits/auto-smollm2-135m.json), [Danube3](linux-waits/auto-danube3-0.5b.json), [Granite MoE](linux-waits/auto-granite-moe.json) and [Qwen2.5](linux-waits/auto-qwen2.5-1.5b.json).

## Reproduce

Build the [Linux desktop runtime](../../DESKTOP.md#linux-x86-64) and pick two CPUs allowed by your operating system. The spin control can be extremely slow with more workers than CPUs.

~~~sh
python3 scripts/fetch_desktop.py smollm2-135m
cc -std=gnu11 -O3 -pthread tests/sync_linux.c -o build/check-linux-waits
taskset -c 0,2 build/check-linux-waits
for t in 2 3; do
    taskset -c 0,2 python3 scripts/bench_barrier.py smollm2-135m --threads "$t" \
        --out "local-runs/barrier-$t.json"
    taskset -c 0,2 python3 scripts/bench_barrier.py smollm2-135m --threads "$t" \
        --inherit --out "local-runs/barrier-inherit$t.json"
done
~~~

To check the same score streams on AVX-512 VNNI hardware after downloading all four GGUFs, use the standalone checker with the CPU launcher settings.

~~~sh
taskset -c 0,2 env PYTHONPATH=scripts python3 - <<'PY'
import json
from pathlib import Path
import bench_avx512 as bench
for model in ("smollm2-135m", "danube3-0.5b", "granite-moe", "qwen2.5-1.5b"):
    ref = json.loads(Path(f"results/desktop/mapped-q4/verified/{model}.json").read_text())
    scores, _ = bench.check_logits(Path("build/linux/bin/check-desktop-logits"),
                                    "avx512", bench.resolve_model(model), 3, no_repack=True)
    if any(scores[k] != ref["parity"][k] for k in scores):
        raise SystemExit(f"Score mismatch for {model}")
    print(model, scores["logits"])
PY
~~~
