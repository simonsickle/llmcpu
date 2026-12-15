# Mapping CPU weights and repacking at load time

On Qwen2.5 1.5B Q4_0, mapping the GGUF directly cut the final resident set by **825 MiB** and finished the 256-token prompt **1.43× faster**. All 16 generated tokens for that prompt matched the repacked run. On a shorter code prompt, the two layouts disagreed on every output token.

On a separate 456-position test, unmodified llama.cpp also produced different scores and winning IDs between layouts. Keep the layout fixed when exact reproduction matters. Run with `--weights mapped` for direct mapping or `--weights repack` to allow repacking at load time.

## Output checks

For each layout we checked 456 positions against a separate unmodified llama.cpp b13171 build. The stock and optimized kernels in the desktop build both matched the reference input IDs, winning IDs and complete FP32 scores bit for bit **within that layout**. The next table compares the two upstream layouts with each other. The last two columns compare the 16 returned IDs per server completion and the decoded text. Token positions start at one.

| Model and raw data | Auto chose | CPU_REPACK MiB | Scores per layout | Same scores | Same top IDs | Code | 256-token prompt |
|---|---|---:|---:|---|---|---|---|
| [SmolLM2 135M Q4_0](weight-layouts/smollm2-135m-q4-0.json) | repack | 55.53 | 22,413,312 | No | No | 1/16 differ, first at #16, different text | Match |
| [SmolLM2 135M Q4_K_M](weight-layouts/smollm2-135m.json) | repack | 7.59 | 22,413,312 | No | No | 1/16 differ, first at #8, different text | Match |
| [Qwen2.5 1.5B Q4_0](weight-layouts/qwen2.5-1.5b-q4-0.json) | repack | 702.84 | 69,282,816 | No | No | 16/16 differ, first at #1, different text | Match |

The SmolLM2 Q4_K_M file contains 166 Q5_0 matrices that stay in their original layout and 16 Q4_K matrices eligible for CPU repacking. The buffer column is the actual repacked allocation reported by llama.cpp, rounded to hundredths of a MiB. The two Q4_0 files use different output layers. [Model details](../../DESKTOP.md#smaller-ggufs).

## Completion latency

Each entry is a median over six fresh server launches per layout. Times are in milliseconds. The ratio is the median of the six within-round repack times divided by mapped times for the full completion. Above one favors mapping. Wins count pairs where mapping took less time. Where output IDs differ, these times compare requests with the same output length.

| Model | Request | Repack first token | Mapped first token | Repack finish | Mapped finish | Ratio | Mapped wins |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 135M Q4_0 | Launch through code | 221.2 | 180.0 | 333.7 | 271.8 | 1.437× | 4/6 |
|  | First code request | 40.9 | 33.3 | 150.8 | 126.5 | 1.250× | 5/6 |
|  | Repeated code | 40.8 | 37.2 | 137.1 | 126.0 | 1.157× | 5/6 |
|  | 256-token prompt | 373.9 | 287.7 | 494.9 | 426.1 | 1.140× | 4/6 |
| SmolLM2 135M Q4_K_M | Launch through code | 167.8 | 150.1 | 264.1 | 241.0 | 1.087× | 4/6 |
|  | First code request | 29.5 | 30.5 | 117.8 | 118.9 | 0.991× | 2/6 |
|  | Repeated code | 30.9 | 29.5 | 129.7 | 121.1 | 1.127× | 4/6 |
|  | 256-token prompt | 258.4 | 201.3 | 371.2 | 322.3 | 1.114× | 5/6 |
| Qwen2.5 1.5B Q4_0 | Launch through code | 3131.7 | 562.6 | 3701.7 | 1432.5 | 2.451× | 6/6 |
|  | First code request | 364.7 | 293.4 | 952.1 | 1146.4 | 0.993× | 3/6 |
|  | Repeated code | 346.7 | 282.6 | 959.4 | 1008.1 | 0.960× | 3/6 |
|  | 256-token prompt | 4406.3 | 2780.5 | 5117.4 | 3659.8 | 1.432× | 6/6 |

The launch row includes local server initialization and the first code request. The following row measures that same request from the client after the server was ready. The server then processed the same code prompt again and a longer query-log prompt. All three requests included text tokenization and streaming. They used direct greedy generation, disabled prompt reuse and ignored end-of-sequence tokens. We checked every streamed ID against the server's independent delivery trace. Every repeat with a given prompt and layout produced the same IDs and text.

## Server memory

These median resident set sizes in MiB include shared pages. Samples were taken after the first request and after the final request. They do not measure peak or private memory.

| Model | Repack first | Mapped first | Repack final | Mapped final |
|---|---:|---:|---:|---:|
| SmolLM2 135M Q4_0 | 270.6 | 214.9 | 276.9 | 221.2 |
| SmolLM2 135M Q4_K_M | 235.1 | 227.3 | 241.8 | 234.1 |
| Qwen2.5 1.5B Q4_0 | 1896.8 | 1070.2 | 1927.5 | 1102.4 |

## Reproduce

We ran the [benchmark](../../scripts/bench_weight_layouts.py) on an AMD EPYC 9V74 Linux VM with AVX-512 VNNI. Three workers shared the mask for logical CPUs 0, 2 and 4. The CPU server used a 4,096-token context and no GPU layers. The layout order alternated between paired launches. The model files had already been hashed and checked, and we left the filesystem cache intact. The launch timer excludes Python startup and a separate process used to prepare the prompts. The results describe the two complete loading settings on this host. Repacking can change the order of floating-point additions. We did not measure which answer was better.

Build the [desktop runtime](../../DESKTOP.md#linux-x86-64) and [upstream checker](mxfp4.md#reproduce). Use matching CPU lists and masks. When a prepared cache selects a third layout for auto, the runner compares explicit repack and mapped options and records the actual automatic choice.

~~~sh
models="smollm2-135m-q4-0 smollm2-135m qwen2.5-1.5b-q4-0"
python3 scripts/fetch_desktop.py $models
for model in $models; do
    taskset -c 0,2,4 python3 scripts/bench_weight_layouts.py "$model" \
        --bin-dir build/linux/bin --reference-dir build/upstream/bin \
        --threads 3 --mask 0x15 --steps 16 --rounds 6 \
        --out "local-runs/weight-layout-$model.json" || break
done
~~~
