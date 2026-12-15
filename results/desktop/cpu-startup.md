# Measuring the cost of the rollback probe

The server normally evaluates a two-token graph to discover whether it can remove just part of a sequence. For some KV caches, [the pinned runtime](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-kv-cache.cpp#L437) already establishes the answer. GPT-OSS uses the [same removal operation for both its attention windows](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-kv-cache-iswa.cpp#L113). For an independent request we can clear the empty memory and skip that extra graph. Loading a new process per question makes those two tokens especially expensive.

## Results

Each pair launched two fresh CPU servers in alternating order. Both received `The` and returned exactly eight generated IDs with no prompt reuse. **All 38 pairs matched**, including input IDs and every output ID. The following times are medians in seconds from server launch. The speedup is the median within-pair ratio of completion times. Individual medians can move differently on a noisy host.

| Model | Weight layout | Pairs | First token with probe | First token without | Finish with probe | Finish without | Paired speedup | Faster finishes |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [GPT-OSS 20B](cpu-startup/gpt-oss-20b.json) | Mapped | 6 | 0.605 | 0.466 | 1.323 | 1.092 | 1.21× | 6 |
| [Qwen3 0.6B](cpu-startup/qwen3-0.6b.json) | Repack | 8 | 0.275 | 0.205 | 0.431 | 0.362 | 1.14× | 7 |
| [Granite MoE](cpu-startup/granite-moe.json) | Repack | 8 | 0.280 | 0.314 | 0.364 | 0.391 | 1.04× | 5 |
| [Qwen2.5 1.5B](cpu-startup/q4_k_m.json) | Repack | 8 | 0.548 | 0.466 | 0.778 | 0.706 | 1.03× | 5 |
| [Qwen3 4B](cpu-startup/qwen3-4b.json) | Repack | 8 | 1.196 | 1.428 | 1.801 | 2.027 | 0.94× | 3 |

The [launcher](../../scripts/local.py) enables this for mapped and prepared weights on supported architectures, plus the Qwen3 0.6B package. The other three repack runs were mixed, so they keep the ordinary probe. The [runtime guard](../../src/desktop/startup.cpp) checks architecture metadata and cache features. Stock, external, interactive, document-checkpoint and speculative sessions keep their original behavior.

The Linux VM exposed an AMD EPYC 9V74 with a four-CPU quota. Three threads used logical CPUs 0, 2 and 4. Timing includes process startup and tokenization. It excludes client interpreter startup, downloading, hashing and server shutdown. Hashing reads the model before launching the first pair, so this measures new processes with recently read files. The test fixes the token count and does not grade a chat answer.

## Reproduce

Build the [desktop CPU runtime](../../DESKTOP.md#linux-x86-64), fetch the [pinned models](../../DESKTOP.md#smaller-ggufs) and prepare the [Qwen2.5 Q4_K_M file](avx512.md#reproduce-on-linux). Choose a CPU mask appropriate to your host.

```sh
for model in qwen3-0.6b granite-moe models/q15/q4_k_m.gguf qwen3-4b; do
    taskset -c 0,2,4 python3 scripts/bench_probe.py "$model" --threads 3 --mask 0x15 \
        --rounds 8 --out "local-runs/probe/$(basename "$model" .gguf).json"
done
taskset -c 0,2,4 python3 scripts/bench_probe.py gpt-oss-20b --threads 3 --mask 0x15 \
    --weights mapped --rounds 6 --out local-runs/probe/gpt-oss-20b.json
```
