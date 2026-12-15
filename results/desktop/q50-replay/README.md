# Does faster Q5_0 prompt processing affect the rest of the reply?

The first token of a 128-token prompt arrived sooner with the default Q5_0 kernel on both CPU paths. **The time to finish a 128-token answer improved on AVX-512VL and was nearly tied on AVX2.** These results come from one mapped SmolLM2-135M-Instruct-Q4_K_M GGUF on a Linux x86-64 VM using three workers.

| CPU path | First token, disabled → default | Paired ratio | Wins | Complete answer, disabled → default | Paired ratio | Wins |
|---|---:|---:|---:|---:|---:|---:|
| AVX2 | 310.9 → 222.5 ms | 1.410× | 11/12 | 1640.7 → 1529.6 ms | 1.007× | 6/12 |
| AVX-512VL | 196.1 → 143.2 ms | 1.373× | 10/12 | 1263.4 → 1080.5 ms | 1.212× | 9/12 |

The two times in each cell are separate medians. For each round we divided the disabled time by the default time, then took the median of the 12 ratios. This pairing explains why the AVX2 completion ratio is close to one even though the separate medians differ by 111 ms. For throughput the ratio is default divided by disabled. A ratio above one favors the default. A tie does not count as a win.

## The short requests are controls

Each fresh server answered the same seven-token prompt before and after the 128-token prompt. The narrow kernel requires at least eight input tokens. The controls therefore measure variation before the kernel can run and look for a lasting change after it runs.

| CPU path | First 7, client rate | Middle 128, client rate | Final 7, client rate | Final 7, last 64 gaps | Final/first rate change |
|---|---:|---:|---:|---:|---:|
| AVX2 | 0.877× (3/12) | 0.952× (5/12) | 1.010× (6/12) | 0.957× (4/12) | 1.088× (9/12) |
| AVX-512VL | 1.164× (7/12) | 1.183× (9/12) | 1.014× (7/12) | 0.985× (5/12) | 0.992× (6/12) |

The client rate spans the 127 intervals from first token to last. For the final column we divided the last control's rate by the first one's within each process and compared those two changes within a round. It is a check for a lingering effect. None of the other measurements are adjusted by the controls.

The initial control already varied by −12.3% on AVX2 and +16.4% on AVX-512VL. The final control's last 64 gaps were slower with the default in both paired medians. During the middle answer, AVX2 lost 4.8% in client delivery rate and 6.3% over the last 64 gaps. The two arm orders gave different results on that last metric, 0.822× and 1.132×. The data do not establish a general generation speedup or a consistent lasting slowdown.

See [all measured values](MEASUREMENTS.md) for startup, server rates, early and late delivery, tail latency, both arm orders and the full range of every comparison. The [AVX2](avx2.json) and [AVX-512VL](vnni256.json) files retain every round, including stalls. The largest recorded token gaps were 511 ms and 307 ms, respectively.

## Check the saved results offline

Run these commands from the repository root with Python 3.11 or newer. The audit and tests use the standard library and require no model, server, special CPU features or network access.

```sh
study=results/desktop/q50-replay
python3 "$study/replay_audit.py" --check-table
python3 "$study/test_replay.py"
```

With no input arguments the auditor verifies the original file and binary fingerprints. It checks the prompt sequences, arm order, CPU controls, product markers, answer digests and gap counts, recomputes the summaries, then compares them to the saved values. The records retain SHA-256 digests instead of raw token IDs or text. The live client performed the token comparisons. The offline auditor can verify the recorded digests and metrics, but cannot reconstruct the raw streams.

## Repeat the experiment

Use the repository's CPU desktop build with the Q5_0 narrow prompt default. Build on Linux x86-64 and obtain the pinned 101 MiB GGUF. Skip acquisition if the exact file is already present.

```sh
scripts/build_desktop.sh
python3 scripts/fetch_desktop.py smollm2-135m
```

The helper uses the repository's ordinary client, prompt generator and bundled CPU server. It reproduces the protocol used for the archived measurements. A new build can have different binary hashes. The runner records them and still requires the original GGUF, prompt IDs and greedy answers.

```sh
study=results/desktop/q50-replay
out=$(mktemp -d)
for isa in avx2 vnni256; do
    taskset -c 0,2,4 python3 "$study/replay.py" \
        --bin-dir build/linux/bin --model smollm2-135m \
        --isa "$isa" --threads 3 --mask 0x15 --rounds 12 \
        --out "$out/$isa.json"
done
python3 "$study/replay_audit.py" "$out/avx2.json" "$out/vnni256.json" \
    --table "$out/MEASUREMENTS.md"
```

If the build script used an existing `build/desktop` directory, set `--bin-dir build/desktop/bin`. You can supply an exact GGUF path with `--model`. Keep the Linux taskset, mask and thread count consistent. Use an even round count and fresh output files. On AVX2-only or AVX-VNNI-only processors, run only `--isa avx2` and pass just its report to the auditor. The `vnni256` mode requires the checked AVX-512VL VNNI path.

## Controls and measurement limits

- Each instruction set has 12 pairs of fresh server processes. The disabled arm ran first in odd-numbered rounds. The default ran first in even-numbered rounds. The two CPU paths ran separately. Compare the two settings within each path.
- Both arms use the same binary, mapped weights, no GPU layers, a 4,096-token context, one slot, no automatic server warm-up, no checkpoints, no speculative decoding and no prompt reuse. The server receives text and generates exactly 128 tokens with greedy sampling. Startup is reported separately. A fresh process can use files already present in the operating system's cache.
- The disabled arm sets `LLMCPU_Q50_PROMPT_256=0`. The default leaves it unset. Both retain the same mapped single-token product. The default prompt marker must appear after exactly 128 delivered tokens, between the first reply and the first output of the middle request. The disabled arm must have no prompt marker.
- Both runs used logical CPUs 0, 2 and 4. Both prompt and generation worker pools had the same mask. The processor supported AVX-512VL VNNI without AVX-VNNI. The AVX2 run disabled VNNI with `LLMCPU_VNNI=0`. The other used `LLMCPU_AVX512=256`, so the prompt tile used 256-bit vectors. These measurements do not describe full-width AVX-512 performance, a separate AVX2 laptop or a GPU.
- Across 48 server processes and 144 completions, all 18,432 output IDs matched the corresponding server delivery traces. Both prompts reproduced the reference token and text hashes, including the 16-token prefix from the shorter comparison. This checks greedy outputs. It does not compare vocabulary logits.
- The client timestamps streamed events before JSON parsing. Tokens in the same event share a timestamp. Each interval is rounded to microseconds. Client throughput uses 127 gaps, with separate rates over the first 16 and final 64 gaps. The 95th percentile is the 121st sorted gap. The server rate comes from its own timing record. The fixed request order, short sample count, virtualized host, token tracing and large observed stalls limit interpretation.

The archived GGUF has 105,454,432 bytes and SHA-256 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`. Both records include the executable SHA-256 values, CPU features, requested worker masks, selected products, individual timings and delivery hashes.
