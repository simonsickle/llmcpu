# Let an idle model give the CPU back

When two models stay in memory on the same cores, one can still consume CPU time after its last token. On Linux, `scripts/local.py --keep-models` now tells the bundled CPU servers to pause their workers once all slots go idle. Switching back to a model reuses its existing context and workers. This change targets back-to-back requests on overlapping CPUs. It leaves a single chat's defaults alone.

## Alternating requests

We kept two copies of the same model open. A request on one server started immediately after the other server's reply. Each used eight input IDs and either four or sixteen generated IDs. Results are client wall times in milliseconds, excluding startup. The first worker count is for generation and the second for the prompt.

- **Default** uses the original polling interval between graphs and after a reply.
- **Idle** leaves polling in place between graphs and pauses workers at the end of a reply.
- **Off** runs with `--poll 0 --poll-batch 0` throughout.

| Model | Workers | Weights | Output IDs | Default ms | Idle ms | Off ms | Idle speedup | Off speedup | Idle speedup, solo |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| [SmolLM2](idle/smol.json) | 2/2 | mapped | 4 | 87.5 | 42.6 | 42.8 | 1.83× (6/6) | 2.06× (6/6) | 0.96× (2/6) |
| [SmolLM2](idle/three.json) | 3/3 | mapped | 4 | 310.7 | 33.8 | 33.6 | 7.72× (6/6) | 8.38× (6/6) | 0.97× (3/6) |
| [SmolLM2](idle/turns.json) | 2/2 | repacked | 16 | 256.7 | 123.6 | 125.1 | 2.13× (6/6) | 2.25× (6/6) | 0.98× (2/6) |
| [SmolLM2](idle/split.json) | 2/3 | mapped | 4 | 52.9 | 36.6 | 37.0 | 2.70× (6/6) | 2.83× (5/6) | 1.44× (4/6) |
| [Qwen3](idle/q8three.json) | 3/3 | mapped | 4 | 458.6 | 135.4 | 128.6 | 3.35× (6/6) | 3.42× (6/6) | 0.90× (2/6) |

Each time is the median of 36 requests. Each speedup is the median of six paired ratios of total request time per round, with the number of faster rounds in parentheses. The three policies rotated through all starting positions. The speedups can differ from ratios of the displayed medians.

Parking helped in every round with alternating servers. Disabling polling entirely was also competitive. With three workers, the Qwen3 solo control slowed down by 10% in this run. Solo times varied even though the models used the same kernels. Recheck the timing on your own host, especially if your workload rarely switches.

### Release build

We repeated the three-worker comparisons on the [released code](https://github.com/simonsickle/llmcpu/commit/54db744) used by the switching check. The inputs and delivered output IDs matched the earlier measurements. Idle parking won all twelve alternating rounds, and leaving polling off throughout also performed well. The solo results support leaving the default for one chat unchanged.

| Model | Workers | Weights | Output IDs | Default ms | Idle ms | Off ms | Idle speedup | Off speedup | Idle speedup, solo |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| [SmolLM2](idle/release/three.json) | 3/3 | mapped | 4 | 311.7 | 40.1 | 33.2 | 6.46× (6/6) | 7.96× (6/6) | 0.96× (3/6) |
| [Qwen3](idle/release/q8three.json) | 3/3 | mapped | 4 | 465.9 | 142.7 | 128.4 | 3.27× (6/6) | 3.49× (6/6) | 0.90× (2/6) |

## CPU time between requests

We sampled each process's user and system ticks during a 250 ms pause after warm-up. Three-worker SmolLM2 used 370 ms of CPU time with default polling, summed across threads. The idle policy reduced that to below the 10 ms tick resolution. During the alternating requests, the inactive server averaged 272 ms of CPU time per request with default polling and less than one tick with the idle policy. For Qwen3 the corresponding averages were 380 ms and less than one tick. These are CPU measurements. Energy use was not measured.

In llama.cpp b13171, the usual polling level of 50 allows each secondary worker up to 6,553,600 checks for a new graph. If a second server starts work during this window, its workers can wait for CPU time while holding up the rest of the team at a barrier. The [server hook](../../src/desktop/CMakeLists.txt) uses the CPU backend's existing pool switch to pause the active pool. The next graph reattaches and resumes the pool. It skips separate draft contexts, mixed backends, single-worker pools, disabled polling and stock runs.

## Checks and reproduction

The measurements used a Linux AMD EPYC 9V74 VM. The two-worker tests used CPUs 0 and 2. The other tests used 0, 2 and 4. SmolLM2 was the 135M Q4_K_M file and Qwen3 was the 0.6B Q8_0 file. The links contain model and server hashes, each request's timings, CPU ticks and hashes of token IDs. Each arm used the same development binary. The [benchmark](../../scripts/bench_idle.py) verified the worker CPU sets, no prompt reuse, exact client and server token IDs, agreement between policies and handoffs between turns. It also measured a warm server by itself before opening the second one.

The [switching check](idle/switch.json) used a separate build from the proposed commit, with SmolLM2 Q4_K_M, Danube3 Q5_K_M and SmolLM2 Q4_0. We asked a question on each, returned to the first conversation, then cleared the second conversation and asked again. All five replies matched byte for byte with idle parking enabled and disabled. The [lifecycle check](../../scripts/check_idle.py) covers cancellation, idle unload and reload, clean shutdown, split pools and the disabled controls.

After the [Linux build](../../DESKTOP.md#linux-x86-64), download the models once. The example repeats the three-worker test. Add `--batch-threads 3 --threads 2` in place of `--threads 3` for the split pools. For two workers in both pools, use `taskset -c 0,2` and `--threads 2`. Select available physical cores on your machine.

```sh
python3 scripts/fetch_desktop.py smollm2-135m
python3 scripts/fetch_desktop.py qwen3-0.6b
taskset -c 0,2 python3 scripts/check_idle.py smollm2-135m
taskset -c 0,2,4 python3 scripts/bench_idle.py smollm2-135m --threads 3 \
  --weights mapped --inputs 8 --steps 4 --turns 6 --rounds 6 --out local-runs/idle-three.json
```

For a separate terminal sharing CPUs with another model, set `LLMCPU_IDLE_PARK=1` when starting the bundled CPU launcher. With `--keep-models` on Linux, use `LLMCPU_IDLE_PARK=0` to restore the previous behavior.
