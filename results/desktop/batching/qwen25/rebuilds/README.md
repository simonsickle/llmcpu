# Qwen2.5 CPU builds on the same requests

In all six checks, the rebuilt one-slot and four-slot servers reproduced every generated token ID and every FP32 score in the corresponding reference. This includes mapped and repacked weights on both builds.

The [first queue tests](../README.md) used a private build of the released native source. Here we rebuilt the whole desktop runtime from `800ef18` and also built its AVX2 test version. Both are CPU-only Linux builds. The AVX2 version removes the 512-bit object, replaces the remaining handwritten VNNI instructions with traps and disables VNNI dispatch. It ran on the same AMD EPYC 9V74 virtual machine. This exercises the fallback without measuring another CPU.

Every test uses the same three logical CPUs (0, 2, 4) and compares four ordered slots to one on the same binary. The offline check also compares both runs to the original one-slot reference using the **same** model, weight layout, input and output limit. Each report has eight requests, 76 generated IDs and 11,547,136 pre-sampling FP32 values per arm. A digest covers every complete vocabulary row. Counts overlap the earlier tests and other builds.

| Build | Weights | Prompt set | Rebuilt report | Earlier reference |
|---|---|---|---|---|
| Normal | Repacked | Short | [CPU](cpu.json) | [Short](../raw/more45-q25.json) |
| AVX2 only | Repacked | Short | [AVX2](avx2-only.json) | [Short](../raw/more45-q25.json) |
| AVX2 only | Repacked | Attention boundary | [AVX2](avx2-boundary.json) | [Boundary](../raw/batch46-q25-boundary.json) |
| Normal | Repacked | Longer prompts | [CPU](cpu-pressure.json) | [Longer prompts](../raw/batch46-q25-pressure.json) |
| Normal | Mapped | Short | [CPU](cpu-mapped.json) | [Mapped](../raw/more45-q25-mapped.json) |
| AVX2 only | Mapped | Short | [AVX2](avx2-mapped.json) | [Mapped](../raw/more45-q25-mapped.json) |

## Reproduce

From the repository root, run the [offline checker](check.py) with Python 3.11 or later.

```sh
python3 -BS results/desktop/batching/qwen25/rebuilds/check.py
```

For live measurements, follow the [Linux setup](../../../../../DESKTOP.md#linux-x86-64) and obtain the pinned `qwen2.5-1.5b` GGUF. Then run the following from the repository root in Bash. Choose a fresh directory. Change the CPU list if necessary and keep the same assignment for both builds.

```bash
scripts/build_desktop.sh --offline
scripts/build_desktop.sh --offline --test-avx2
out=local-runs/qwen25-rebuild
mkdir "$out"
base=(taskset -c 0,2,4 python3 -B tests/slot_replay.py qwen2.5-1.5b --slots 4 --steps 6 --controls exact --scores)
cpu=(--binary build/linux/bin/llama-server)
avx=(--binary build/desktop-avx2/bin/llama-server --avx2)
"${base[@]}" "${cpu[@]}" --weights repack --out "$out/cpu.json"
"${base[@]}" "${avx[@]}" --weights repack --out "$out/avx2-only.json"
"${base[@]}" "${avx[@]}" --weights repack --scenario boundary --out "$out/avx2-boundary.json"
"${base[@]}" "${cpu[@]}" --weights repack --scenario pressure --out "$out/cpu-pressure.json"
"${base[@]}" "${cpu[@]}" --weights mapped --out "$out/cpu-mapped.json"
"${base[@]}" "${avx[@]}" --weights mapped --out "$out/avx2-mapped.json"
python3 -BS tests/slot_audit.py "$out"/*.json
```

The archived checker pins the original binaries and reports. The last command validates new runs against their own solo controls. The native program can choose a different number of shared calls as requests finish in different orders. These checks measure numerical agreement. Use the [paired timing runs](../README.md#warm-queue-timing) for speed.
