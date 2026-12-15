# Invalid pilot timing

The [original pilot](pilot/raw.jsonl) passed the numerical checks. **Discard every timing and payback estimate in this directory.** The graph workers shared a logical CPU. These files retain the original source, [input hashes](pilot/inputs.sha256), executable digest, [trace](pilot/trace.log) and [summary](pilot/summary.txt) for diagnosis.

## Cause

The pinned [GGML pthread setup](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/ggml/src/ggml-cpu/ggml-cpu.c#L3514-L3538) assigns secondary workers first. With a strict mask of 0, 2 and 4, worker 1 takes CPU 0, worker 2 takes CPU 2 and the caller, worker 0, takes CPU 4.

The [original benchmark](bench.cpp) creates the pool before packing. It starts two secondary packers and runs `part(0)` on the caller. That function calls `pin(worker*2)`. Worker 0 moves to CPU 0, which worker 1 already uses. The two workers then contend during graph synchronization. The smallest graph timings clustered near 8 ms in both arms. The old trace records no per-worker CPU IDs. The collision follows from the affinity assignments in the two sources.

## Correction

The [revised benchmark](../bench.cpp) starts three temporary packers on CPUs 0, 2 and 4, joins them and verifies the caller’s mask. Preflight requires a distinct CPU and a single-CPU mask for every graph worker. The benchmark checks the current CPU again during each subsequent graph call. The [corrected runs](../tables.md) record the exact worker assignments on both input variants of both arms.

For a source comparison run `diff -u invalid/bench.cpp bench.cpp` from the parent directory. The archived scripts preserve their historical directory assumptions. Use the [corrected runner](../README.md#reproduce) for measurements.
