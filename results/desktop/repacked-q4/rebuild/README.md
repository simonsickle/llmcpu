# Checking both AVX-512 Q4 paths in one Linux build

The mapped Q4_0 prompt split and the optional repacked Q4_K generation path now share a CPU build. The mapped gate requires an 8,960-to-1,536 projection with at least 16 inputs in the matrix call. The Q4_K path needs `LLMCPU_Q4_REPACK_GEMV=1`. Neither feature needs a new model file.

The [executable digests](binaries.json) cover the regular Linux and AVX2-only builds. The archived model-specific checks below use the regular build on an AMD EPYC 9V74 Linux VM with three workers on guest CPUs 0, 2 and 4. Native Windows execution and GPU inference were outside this check.

| Workload | Values checked per arm | Comparison |
|---|---:|---|
| [Qwen2.5 1.5B Q4_K_M](qwen2.5-1.5b.json) | 71,713,792 | Repacked prior and two-stream kernels against unmodified b13171 |
| [Qwen3 4B Q4_K_M](qwen3-4b.json) | 71,713,792 | Same, using the larger GGUF |
| [Qwen2.5 1.5B Q4_0](q40.json) | 69,282,816 | Mapped stock, split on and split off against unmodified b13171 |
| [Qwen2.5 1.5B queue](cpu.json) | 11,547,136 | Ordered four-slot and solo CPU_REPACK against the [previous Linux build](../../batching/qwen25/rebuilds/README.md) |

Every check matched all score digests and token IDs. The two repacked checks cover 456 fixed positions plus 16 singleton steps. The Q4_0 check covers 456 positions including a 17-token prompt and full 32-token groups. The queue test covers 76 generated positions across eight requests at the default kernel settings. Counts overlap earlier experiments. Different quantizations or weight layouts have their own controls.

We also tested the AVX2-only build, Haswell instruction emulation, the stock path and the assembly calling convention on Linux. The synthetic checks include late signed −128 activations, non-multiple row counts, output guards and the four floating-point rounding modes. The Q4_K positive test required the packed x16 marker. The AVX2-only and stock controls rejected that marker. Timing results for the original experimental builds are separate in the [two-stream benchmark](../README.md) and [split prompt study](../../q40-split/server/README.md).

## Reproduce

From the current repository root, run the offline check with Python 3.11 or newer.

```sh
python3 -BS results/desktop/repacked-q4/rebuild/check.py
```

The checker compares the new records with the earlier score and dispatch records, allowing the build fingerprints to change. It validates the server's score and input hashes by request, so the number of shared calls may differ. It cannot reconstruct the score values from their hashes.

For fresh runs, use the [Linux build](../../../../DESKTOP.md#linux-x86-64) and the [independent checker](../../q40-split/README.md#reproduce). Use a new output directory and install all three GGUFs from `scripts/fetch_desktop.py`.

```bash
set -eu
scripts/build_desktop.sh --offline
scripts/build_desktop.sh --offline --test-avx2
out=local-runs/q4-rebuild
mkdir "$out"
LLMCPU_Q4_REPACK_GEMV=1 LLMCPU_TRACE=1 build/linux/bin/check-kquants
LLMCPU_Q4_REPACK_GEMV=1 LLMCPU_TRACE=1 build/desktop-avx2/bin/check-kquants
LLMCPU_Q4_REPACK_GEMV=1 LLMCPU_STOCK=1 build/linux/bin/check-kquants --stock
LLMCPU_TRACE=1 build/linux/bin/check-kquants --q40-prompt256
run=(taskset -c 0,2,4 python3 -B)
for model in qwen2.5-1.5b qwen3-4b; do
    "${run[@]}" results/desktop/repacked-q4/model.py "$model" --scores \
        --bin-dir build/linux/bin --reference-dir build/upstream/bin --out "$out/$model.json"
done
"${run[@]}" scripts/bench_avx512.py qwen2.5-1.5b-q4-0 --no-repack --compare-q40-large \
    --threads 3 --mask 0x15 --prompt 128 --bin-dir build/linux/bin \
    --reference-dir build/upstream/bin --check-only --out "$out/q40.json"
"${run[@]}" tests/slot_replay.py qwen2.5-1.5b --slots 4 --steps 6 --controls exact --scores \
    --binary build/linux/bin/llama-server --weights repack --out "$out/cpu.json"
python3 -BS tests/slot_audit.py "$out/cpu.json"
```
