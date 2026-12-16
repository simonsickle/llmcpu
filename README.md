# llmcpu

llmcpu measures how fast a desktop CPU can run a large language model **without changing its answers**. It combines handwritten x86-64 assembly for the inner loops with a way to let the model check several guessed tokens in one pass over its weights. Each speedup is tested against an unmodified reference. The results that went against the CPU are published beside the ones that went for it.

There are two parts.

- The **[desktop runtime](DESKTOP.md)** runs text GGUFs offline, from [small Qwen3 and Granite models](DESKTOP.md#smaller-ggufs) to Inkling 2 Mini, Qwen4 35B A3B and Qwen3.8 27B. It is a pinned llama.cpp build with [AVX2 and AVX-VNNI](src/desktop/kquants.S), [AVX-512 VNNI](src/desktop/kquants_vl.S) and target-verified token proposals. Windows 11 is the main target and [Linux builds too](DESKTOP.md#linux-x86-64).
- The **standalone Linux engine** runs Qwen2.5 Instruct 0.5B, 1.5B and 3B, TinyLlama 1.1B Chat and TinyStories without llama.cpp. Its kernels include [AVX-512 BF16](src/qwen/bf16.S), [AVX2](src/qwen/avx2.S) and [INT8 and Q4](src/dot.S).

## Try a small model

Build the CPU runtime for [Windows](DESKTOP.md#windows-setup) or [Linux](DESKTOP.md#linux-x86-64). The following example downloads a 784 MiB mixture-of-experts GGUF once. Chat runs locally. On Windows use `python` in place of `python3` if needed.

```sh
# Linux x86-64, first build
scripts/build_desktop.sh

# After building on either platform
python3 scripts/fetch_desktop.py granite-moe
python3 scripts/local.py granite-moe "What is a CPU cache?" --ctx 2048 --steps 96
```

On Linux, `python3 scripts/prepare_weights.py granite-moe` can prepare a 577 MiB file for repeated launches. The [disk read-ahead experiments](results/desktop/read-ahead.md) found that reading the shared weights first and the selected experts on demand gave faster first tokens than loading the whole pack in the background.

On an AVX-512 VNNI CPU, try `LLMCPU_GRANITE_ROWS=1` with mapped Granite weights. With [two workers](DESKTOP.md#granite-on-two-avx-512-workers), a five-request mix ran 8.6% faster overall and 19.9% faster after the first tokens. With [three workers](DESKTOP.md#granite-on-three-avx-512-workers), three warm workloads improved by 8–11%. With [four workers](DESKTOP.md#granite-on-four-avx-512-workers), two runs of the five-request mix improved by 4.5–7.3%. Each comparison keeps the worker count fixed. The first token can take longer on a fresh server, and some repacked workloads ran slower.

For a smaller download, try `smollm2-135m` (101 MiB) or `danube3-0.5b` (303 MiB) in both commands above. [Reading the original GGUF](results/desktop/mapped-q4.md) with `--weights mapped` avoids a separate weight pack. SmolLM2 reached 949 prompt tokens/s and 206 generated tokens/s with three CPU workers on the AVX-512 test machine. These are throughput tests on a 135M model. Larger models have different memory requirements and speeds.

For an 88 MiB download, try `smollm2-135m-q4-0` with `--weights mapped`. The [Q4_0 and Q5_0 tests](results/desktop/mapped-q40.md) reached 965 prompt tokens/s and 205 generated tokens/s on this model. That was 1.55× and 1.59× native llama.cpp on the same three CPU workers. Repacking can change the generated answer, so use the same layout when comparing results.

For **Qwen2.5 1.5B or Qwen3 4B** chat on AVX-512 VNNI, try [`--tuned-ops`](DESKTOP.md#four-row-decoding-for-mapped-q4_k). It selects mapped Q4_K_M weights and requests four-row decoding. The tuned command finished sooner in [15 of 16 paired launches](results/desktop/avx512/q4-decode/command/summary.md). For the kernel alone, set `LLMCPU_Q4_GEMV4=1` and use `--weights mapped`. On a running server with three Linux workers, generation sped up by [1.127× on Qwen2.5 and 1.205× on Qwen3](results/desktop/avx512/q4-decode/four/summary.md). First tokens took longer. Including that wait, the paired speedups were 1.075× and 1.131×.

The [two-client test](results/desktop/avx512/q4-decode/two/streams/serve/summary.md) measures AVX-512 decoding when two Qwen2.5 1.5B users generate text at the same time.

The [AVX2 and 256-bit VNNI test](results/desktop/avx2/q4-shared/two/summary.md) compares sharing Q4_K weights across simultaneous Qwen2.5 requests with reading them separately.

For mapped Q4_K prompts, [compare two AVX-512 tile shapes](results/desktop/avx512/q4-prompt/wide/summary.md). The [16-row option](DESKTOP.md#processing-16-weight-rows-at-a-time) changes the way the CPU reads multiple input tokens.

On Qwen2.5 1.5B Q5_K_M, try [four-row AVX-512 decoding](DESKTOP.md#four-row-decoding-for-mapped-q5_k) with `LLMCPU_Q5_GEMV4=1` and `--weights mapped`. Generation rose from 27.25 to 33.68 tokens/s on three workers. Both requests finished sooner in all eight pairs, with a longer wait for the first tokens.

For five-bit weights, use `danube3-0.5b-q5` or `qwen2.5-1.5b-q5`. In the [Q5_K_M comparison](results/desktop/mapped-q5.md), AVX-512 processed prompts 1.90× and 1.79× as fast as the same build with the Q5_K kernels disabled. AVX2 also improved prompt throughput on both models. Generation gains were smaller.

For **short independent prompts**, the [JSON Lines client](DESKTOP.md#independent-prompts) defaults to four slots. With three CPU workers, four slots improved queue throughput over one by [24% on Granite and 49% on Qwen3 0.6B](results/desktop/batching/README.md) and [54% on Qwen2.5 1.5B](results/desktop/batching/qwen25/README.md). For a busy queue on Granite or Qwen3, try `--slots 8 --ctx 256`. In a [16-request test](results/desktop/batching/eight/release/summary.md) with fixed output lengths and a running server, eight slots improved throughput over four by 17% on Granite and 11% on Qwen3. First tokens took longer.

For two simultaneous Qwen2.5 1.5B prompts, try [`--tuned-ops` with two mapped slots](DESKTOP.md#two-qwen25-prompts-at-once). The [whole-command results](results/desktop/batching/qwen25/two/summary.md) compare one slot, two slots and tuning with two slots on each CPU path.

For four longer Qwen2.5 1.5B replies, [compare two and four slots](DESKTOP.md#four-qwen25-prompts-at-once). In the [whole-command test](results/desktop/batching/qwen25/four/summary.md), four ordinary slots on AVX-512 VNNI finished the queue in 6.04 seconds versus 12.47 for one. The first answer arrived later. On AVX2 or 256-bit VNNI, add `--tuned-ops` to try grouped weight reads.

For four simultaneous Qwen2.5 requests, compare the [four-input server kernels](DESKTOP.md#four-simultaneous-qwen25-requests). The [measured intervals](results/desktop/avx512/q4-decode/four-inputs/serve/summary.md) separate time to first tokens, generation and time until all four streams close.

If shorter replies leave gaps between busy slots, try [`--slot-gaps`](DESKTOP.md#grouping-active-slots) with Granite or Qwen3 0.6B. It groups active requests on three workers. The [32-chat comparison](results/desktop/batching/eight/gaps/command/cli/summary.md) includes startup and delivery of the answers in order.

For **a Linux pipe that stays open**, add [`--live`](DESKTOP.md#live-input-on-linux) to the multi-slot client. The [11-request test](results/desktop/batching/live/summary.md) checks delivery when a program waits for replies before submitting its next group.

For [fixed-choice classification](DESKTOP.md#classify-messages-with-fixed-labels), try `python3 scripts/label_prompts.py qwen2.5-1.5b messages.jsonl --threads 3`. The client can identify the complete label from a short, unambiguous prefix. See the [speed and accuracy checks](results/desktop/batching/labels/command/summary.md).

For **CSV lookups by name**, [select matching rows](DESKTOP.md#selecting-rows-from-a-csv) before asking the model. On three directory questions, this cut the [whole command](results/desktop/batching/prefix-blocks/dense/long/focus/summary.md) from 17.56 to 2.41 seconds on Qwen2.5 1.5B and from 41.35 to 4.99 seconds on Qwen3 4B. Both answered all three correctly after selection. Row selection changes the prompt and can change the answer.

For **one shared document**, repeat the document at the start of each question and use [`--reuse-prefix`](DESKTOP.md#shared-documents). With three workers, [eight directory questions](results/desktop/batching/prefix-blocks/release/summary.md) ran **3.89× as fast on Qwen3 0.6B** and **2.91× as fast on Granite** as recomputing every prompt. This includes the first uncached request on a running server. Use up to 4,096 tokens on Granite or 8,192 on Qwen3 0.6B. At 2,048 tokens Qwen3 0.6B can also [reuse parts of a block](DESKTOP.md#partial-blocks-on-qwen3). On Qwen3 0.6B with an 8,192-token context, [adding `--tuned-ops`](DESKTOP.md#tuned-attention-for-shared-documents) to `--reuse-prefix` cut median time for three questions from 57.28 to 34.37 seconds.

For `qwen2.5-1.5b` and `qwen3-4b`, try `--reuse-prefix --threads 3 --steps 16` with the same JSON Lines client. In [three questions sharing one document](results/desktop/batching/prefix-blocks/dense/combined/serve/summary.md), the running server finished the queue 1.78× and 1.62× as fast respectively. Each model used the original mapped Q4_K_M file and a 2,048-token context. If the shared text ends inside the last block, [`--partial-prefix`](DESKTOP.md#partial-blocks-on-qwen25-and-qwen3-4b) can also reuse groups of 32 tokens. The two follow-up waits for the first token fell from 3.03 to 1.08 seconds on Qwen2.5 and from 7.52 to 3.32 on Qwen3 4B in a separate comparison.

For longer shared documents, add `--ctx 4096`. With three workers, [three questions](results/desktop/batching/prefix-blocks/dense/long/summary.md) took 40.67 seconds from scratch and 15.90 with reuse on Qwen2.5. On Qwen3 4B, combining reuse with `--tuned-ops` cut the median from 116.23 to 38.22 seconds.

For **several interleaved documents**, try [`--reuse-prefix --prefix-window 8`](DESKTOP.md#interleaved-documents). Grouping eight plain-text questions sped up the [whole command](results/desktop/batching/prefix-blocks/window/commands/summary.md) by 1.87× on Qwen3 0.6B and 1.79× on Granite over plain prefix reuse. Answers stay in input order. For [dense Qwen chat](results/desktop/batching/prefix-blocks/dense/window/summary.md), use the same option with complete blocks at 2,048 or 4,096 positions. Omit the window for interactive input. On Linux, [keep four prompt histories](DESKTOP.md#four-prompt-histories) for interactive questions across several documents on Granite, Qwen3 0.6B or [dense Qwen](results/desktop/batching/prefix-blocks/interleaved/dense/summary.md).

The [shorter attention comparison](results/desktop/kv-wide/medium/summary.md) covers warm Qwen3 0.6B replies starting at 1,025, 1,537 and 1,793 input tokens with three workers. See [the settings](DESKTOP.md#long-context-qwen3-attention) for `LLMCPU_KV512_MID=1`.

For **Qwen3 0.6B chat on Linux**, [plain chat with three or four workers](DESKTOP.md#automatic-attention-for-qwen3-06b) can select AVX-512 attention automatically. The [launcher comparison](results/desktop/avx512/prompt-attention/automatic/summary.md) measures the wait for a short answer and for an answer about an article. Add `--plain-ops` to compare on your machine.

For **a short question with a large context on Linux**, the launcher can [allocate KV pages on demand](DESKTOP.md#allocate-the-kv-cache-as-needed-on-linux). With 8,192 positions and three workers, [Qwen3 0.6B returned the first byte](results/desktop/kv-wide/pages/command/summary.md) in a median 0.41 seconds, down from 1.98. Use plain chat on Qwen3 0.6B, or `--tuned-ops` on Qwen2.5 1.5B and Qwen3 4B.

For **one long Qwen3 0.6B conversation** on an AVX-512 VNNI machine, try [paired attention and prefetch](DESKTOP.md#long-context-qwen3-attention) with one to four workers. Use `--tuned-ops --ctx 8192 --threads 3 --batch-threads 3 --weights mapped`. The [launcher](results/desktop/avx512/prompt-attention/command/summary.md) reports which prompt and decode operations ran. With three Linux workers and a reused prompt, [extending paired attention past 4,096 keys](results/desktop/kv-wide/long/serve/summary.md) sped up 16 decode steps by 1.28× at 4,097 tokens and 1.61× at 7,169.

For a long Qwen3 0.6B conversation on Linux, see [transparent huge pages](DESKTOP.md#transparent-huge-pages-for-the-kv-cache) and [measured cache coverage](results/desktop/kv-wide/pages/huge/summary.md).

For [longer Qwen3 4B conversations](DESKTOP.md#paired-qwen3-4b-decoding-beyond-4096-keys), [warm-cache tests](results/desktop/kv-wide/quad/long/summary.md) cover 4,097 and 7,169 input tokens on three workers.

For [Qwen3 4B](DESKTOP.md#qwen3-4b-attention) on AVX-512 VNNI, try `--tuned-ops --ctx 4096 --threads 3 --batch-threads 3`. On a [3,264-token article question](results/desktop/avx512/prompt-attention/four/command/summary.md) with three Linux workers, adding prompt acceleration to paired decoding cut the median wait for the first answer byte from 68.22 to 54.75 seconds, including startup. On a warm cache, 16 decode steps ran at 1.206× and 1.441× the default rate at 2,049 and 3,585 prompt tokens.

In a [5,242-token article question](results/desktop/avx512/prompt-attention/command/summary.md) on Qwen3 0.6B, `--tuned-ops` cut median time from launch to the first answer byte from 51.64 to 34.36 seconds. The [prompt comparison](DESKTOP.md#reading-a-long-qwen3-prompt) also covered 512, 2,048 and 4,096 tokens. These tests used three Linux CPU workers.

For turning a list into JSON, try `--schema tests/qwen/string-list.json --draft schema` on `qwen3-0.6b` or `qwen2.5-1.5b`. In [five rounds with 24 names](results/desktop/grammar-qwen.md) the target verified every proposal and completed the list 2.28× and 1.91× faster than direct constrained generation, respectively. For longer lists, [`--schema-forecast`](DESKTOP.md#forecast-a-json-list) finished sooner than the 15-token setting in six of eight fresh launches on the same 24 names. To shorten pauses between chunks, try [`--schema-forecast --draft-tokens 31`](results/desktop/grammar-qwen/forecast/stream/summary.md).

To convert [a JSON array to CSV or Python](DESKTOP.md#convert-json-records), try `--draft splice` on a regular array of string fields. For Python, Qwen3 4B passed [both 16-record checks](results/desktop/row-forecast/examples/summary.md) when the prompt included a worked example.

For repeated edits and table conversions, try `--draft splice`. In [four rounds on Qwen3 4B](results/desktop/row-forecast.md#making-the-first-prediction-earlier), CSV conversion finished 2.14× faster, generating 24 Python print statements finished 2.39× faster and verbatim copying finished 2.22× faster than direct decoding. All three outputs passed strict checks. All guesses are verified by the model. Spontaneous writing can be slower.

To use [a smaller Qwen3 as a draft](DESKTOP.md#use-a-smaller-local-model-for-proposals), rebuild the bundled server for the [early-stop fix](results/desktop/draft-model/early-stop/summary.md). The target checks every proposed token it accepts.

For a larger mixture-of-experts model, [run GPT-OSS 20B](DESKTOP.md#gpt-oss-20b) directly from an 11.28 GiB GGUF. On a 16 GiB Linux VM with three CPU workers, [AVX-512 MXFP4 and Q8_0](results/desktop/mxfp4.md) reached **44.28 prompt tokens/s and 10.46 generated tokens/s**. Median paired speedups over native llama.cpp on the same CPU were 2.66× and 1.30× across four rotations.

On Linux, try `python3 scripts/local.py gpt-oss-20b 'What is a CPU cache?' --tuned-ops --threads 3 --ctx 2048 --steps 128`. The preset asks for each layer’s selected expert weights together. [Cold launches](results/desktop/read-ahead.md#reading-gpt-oss-without-a-pack) benefited most. For repeated requests with the file already in memory, compare `--weights mapped` without the preset.

For longer mapped GPT-OSS prompts, try [sharing expert weights across prompt positions](DESKTOP.md#sharing-expert-weights-across-prompt-positions) with `LLMCPU_MX_TRIPLE=1` on AVX-512 VNNI. The [128- and 767-token measurements](results/desktop/mxfp4-panel/triple/prompt/summary.md) include prompt processing and time to first token.

For a **cold GPT-OSS 20B queue on Linux**, try [selected expert reads with prompt reuse](results/desktop/batching/prefix-blocks/gpt-oss/layer-queue/summary.md). Add `--tuned-ops --threads 3` to the JSON Lines client with `--reuse-prefix`.

If an answer makes the next GPT-OSS question recompute a shared document, try [`--extend-rewind`](DESKTOP.md#keep-a-longer-gpt-oss-prefix). The [cache test](results/desktop/batching/prefix-blocks/gpt-oss/extended/summary.md) skipped 512 prompt tokens on each of two follow-ups.

For [GPT-OSS queues](DESKTOP.md#gpt-oss-queues), choose `--reuse-prefix` or `--recompute-prefix`. Ordinary chat returns only a complete final answer or `null` with `answer_status`. The optional `--answer-only` changes the prompt and can affect accuracy.

On a [32-vCPU Vercel Sandbox](results/desktop/vercel-qwen4/README.md), Qwen4 35B A3B Q4_K_M generated 15.63 tokens/s with 12 workers and mapped weights. The low-latency preset produced the same tokens at 6.37 tokens/s on this prompt.

See [vocabulary loading and time to first output](DESKTOP.md#loading-large-bpe-vocabularies) for the effect of indexing special tokens in large BPE vocabularies.

To compare CPU worker counts on your own machine, run `python3 scripts/tune_workers.py granite-moe --weights mapped` after downloading the model. The [tuner](results/desktop/workers/README.md) rejects settings that change a tested answer and prints flags for the launcher. To [check Granite's AVX-512 schedule](DESKTOP.md#check-granite-on-your-cpu) at a fixed worker count, run `python3 scripts/confirm_granite.py --threads 3 --weights mapped`.

For Qwen3 0.6B in Q8_0, [16-token AVX-512 prompt processing](results/desktop/q8-prompts.md) reached 349 tokens/s on a 256-token prompt. Across 64, 256 and 509 tokens, the median paired speedup was 1.28× over the prior AVX-512 build and 1.42× over native llama.cpp on the same CPU.

## Results at a glance

On a three-worker AMD EPYC 9V74 VM, [AVX-512 VNNI tests on four GGUFs](results/desktop/avx512.md#cpu-throughput-on-real-ggufs) showed **1.45–2.62× faster prompt processing and 1.06–1.24× faster generation** than the previous llmcpu build. All 230,263,128 checked logits matched. Qwen3 4B Instruct ran at 88 prompt tokens/s and 14.9 generated tokens/s. The report includes native llama.cpp on the same CPU, measured separately.

| Question | Measured answer |
|---|---|
| Are the kernels alone faster, with the same tokens out? | Yes. The desktop build [finishes requests 1.11× to 2.27× sooner](results/desktop/latency.md) than the stock kernels in the same llama.cpp build, with the same GGUF and worker pools. Long prompts gain the most. The standalone engine [decodes about 1.3× to 1.5× faster](#benchmark-tracker) than llama.cpp. |
| What do verified proposals add? | On the desktop, [0.90× to 3.97× over direct CPU decoding](results/desktop/README.md#warm-requests-with-the-low-latency-preset) across 16 cases. Edits and copying gain 2.1× to 4.0×. Two ordinary-generation cases on Inkling got slower. On the standalone engine, a Q4 draft with full verification brings the total to [1.62× to 2.49× over llama.cpp](#benchmark-tracker). |
| Do the answers change? | Not in any listed test. The desktop kernels [matched all 317,694,288 reference scores](results/desktop/checks.md) bit for bit, and all 32 preset outputs matched direct CPU decoding. The standalone engine [matched llama.cpp](#accuracy-checks) on all 512 generated tokens in every trial with a maximum logit error of 0. |
| Does a CPU beat an RTX 4090? | Not on ordinary generation, where the 4090 [finishes about 7× to 37× sooner](results/desktop/latency.md). On four highly predictable tasks the CPU with proposals [beat ordinary greedy CUDA](results/desktop/ranges-direct.md) in 16 of 16 pairs, by 1.17× to 1.31×. With [the same predictor on the GPU](results/desktop/ranges-same.md), the 4090 won every pair. |

The large-model desktop comparisons in the table come from a Core i9-13900K with 96 GB of DDR5 and an RTX 4090. The standalone and AVX-512 desktop tests used AMD EPYC 9V74 virtual machines. Each report states its trial count.

## Where the speed comes from

Generating a token on a CPU is limited by memory traffic more than by arithmetic. The active weights are far larger than the cache, so each new token streams them from RAM again. Eight performance cores on the test desktop [read 91 GB/s](results/desktop/cache.md).

1. **Kernels that decode each weight block once.** The assembly unpacks a quantized block once and applies it to four or eight inputs or rows together. It uses `vpdpbusd` and `vpdpwssd` for the integer dot products and keeps the rounding points of the original kernels. This helps prompt processing most. See [what the assembly changes](DESKTOP.md#what-the-assembly-changes).
2. **Several tokens per weight read.** A cheap source guesses the next tokens. It can be a small draft model, a prediction head, text copied from the prompt or the pattern in a numeric series. The full model then checks all the guesses in one pass and keeps the prefix it agrees with. On Qwen4, the weights selected for eight positions [amount to about 1.49 single-token reads](results/desktop/expert-windows.md). Wrong guesses still cost time. Before counting the cost of guessing, the [break-even acceptance rate](results/desktop/replay-windows.md) for eight positions was 57.8% on Qwen4, 72.0% on Inkling and 31.5% on Qwen3.8.
3. **Scoring only the tokens that can win.** For greedy decoding, a small three-bit matrix bounds every vocabulary score. The original weights then rescore the possible winners. See [the bounds and fallbacks](results/desktop/matrix-methods.md).

## What this does not show

- **Greedy decoding only.** The launcher and every measurement use temperature 0. Vocabulary screening requires it.
- **Limited hardware coverage.** The Windows presets are tuned to one i9-13900K's core layout. The Linux AVX-512 results use a shared VM and ordinary GGUF settings.
- **Few trials.** Most tables use two to four. The standalone numbers come from a shared VM with noisy timing.
- **Proposals can lose.** With the low-latency preset, ordinary generation on Inkling ran at 0.90× of direct CPU decoding. Verified text also arrives in bursts. In the [alternating test](results/desktop/ranges-direct.md) the median longest pause was 2.3 s on the CPU and 22 ms on CUDA.
- **The standalone baseline has no draft model.** The 1.62× to 2.49× figure compares a draft plus verification against plain llama.cpp decoding. Both sides use BF16 weights, which few people run on a CPU.
- **x86-64 only.** The desktop binary needs AVX2 and selects wider kernels at runtime. There is no ARM port.
- **No 1,000× result.** Several reports include a distance-to-1,000× column. No measurement here supports a claim of that size.

## Why it might be useful to you

- **You run local models without a large GPU.** Against the stock kernels on the same CPU and the same file, the desktop build is faster today and returns the same tokens.
- **You work on llama.cpp or ggml kernels.** The Q4_K, Q5_0, Q6_K and Q8_0 routines keep ggml's rounding. The original kernels stay linked into the same binary, so `--backend stock` gives an A/B run. They are candidates for upstreaming.
- **You study speculative decoding.** The reports give acceptance rates, break-even points and the cases where proposals lose, all with the target model verifying every guess.
- **You want a parity harness.** The checks compare every vocabulary score and every generated token with a reference. They can be reused for other kernel work.

## Help wanted

This is research code from one person, measured on two machines. The most useful contributions are measurements I cannot make and ports I have not started.

- **Run it on your CPU.** More measurements on Zen 4, Zen 5, Intel chips without efficiency cores and laptops would help. On Linux or WSL2, `python3 scripts/desktop.py q05 --compare` writes `summary.json`, `workers.csv` and `machine.json` under `local-runs/`. On Windows, `.\llmcpu.ps1 qwen4 "A guide to reading a query plan" --steps 128 --bench 3` prints JSON. Open an issue with the output. It includes the prompt's token IDs, so use a prompt you are happy to share.
- **A fair speculative baseline.** Run llama.cpp with its own draft model on the [same prompts](tests/qwen/prompts.txt).
- **A model too large for the GPU.** The test desktop has 96 GB of RAM and 24 GB of VRAM. A model that needs partial offload is where a CPU path might win outright. That has not been measured.
- **AVX-512 comparisons.** Compare [the 256-bit and 512-bit paths](DESKTOP.md#avx-512-on-the-desktop) on the same GGUF, with the same worker count. Include both prompt and generation rates.
- **A preset that never loses to direct decoding.** The controller already pauses unprofitable proposals. On Inkling it still [finishes ordinary generation later](results/desktop/latency-pause-inkling2.md) than direct decoding.
- **Sampling.** Proposals and screening at temperatures above zero are untested.
- **An ARM port.** NEON and SVE versions of the kernels for Apple Silicon and other ARM machines.
- **CI and upstreaming.** A workflow that runs the kernel checks, and patches to llama.cpp for the kernels that preserve its results.

A change that speeds things up should keep the parity checks passing. Use `make check check-avx2` for the standalone engine, plus `make check-bf` on AVX-512 BF16 hardware, and `check-kquants` for the desktop build. A change that alters output tokens should be opt-in and say so.

## Native Windows 11

Run `.\scripts\build_desktop.ps1 -CheckCpu` in PowerShell to [check x64 instruction support](DESKTOP.md#windows-setup) before downloading models. The check needs the Visual Studio C++ tools and Windows SDK. AVX-VNNI is optional. The desktop speeds below are specific to the measured machine.

For the full build also install Python 3.11+ and Git, then build once and select a local model. The launcher checks `models/` and your LM Studio model directory. For a new machine, the optional fetch command in [DESKTOP.md](DESKTOP.md) installs pinned weights.

```powershell
.\scripts\build_desktop.ps1
.\llmcpu.ps1 qwen4 "Explain how CPU caches affect model inference."
.\llmcpu.ps1 inkling2
```

For faster launches, prepare the weights once on a local SSD. The launcher automatically reuses them. See the [desktop guide](DESKTOP.md), [cache tests](results/desktop/cache.md) and [measured CPU and RTX 4090 results](results/desktop/README.md).

```powershell
.\.venv-win\Scripts\python.exe scripts\prepare_weights.py inkling2 qwen4
```

For repeated requests, try `.\llmcpu.ps1 qwen4 --low-latency`. The launcher uses any local tables and prediction head it finds. The target verifies each guess. The [CPU and 4090 timings](results/desktop/README.md#warm-requests-with-the-low-latency-preset) cover time to first token, generation speed and the whole request. On this desktop a Qwen4 variable rename took 2.28 seconds with the preset, 6.39 seconds with direct CPU generation and 0.81 seconds on CUDA.

## Standalone Qwen2.5 on Intel desktops with WSL2

Use Ubuntu inside WSL2. The Core i9-13900K can run the 256-bit AVX2 build. The launcher checks which instructions the guest sees and uses AVX-VNNI for draft tokens when available. The benchmarks below were measured on a separate AMD machine.

If needed, install [WSL2](https://learn.microsoft.com/windows/wsl/install) from administrator PowerShell with `wsl --install -d Ubuntu-24.04`, restart if prompted and launch Ubuntu. In the Ubuntu terminal, clone into the Linux home directory so model reads stay on the Linux filesystem.

```bash
sudo apt update
sudo apt install -y build-essential cmake git curl python3 python3-venv
git clone https://github.com/simonsickle/llmcpu ~/llmcpu
cd ~/llmcpu
python3 scripts/desktop.py --check
python3 scripts/desktop.py q05
.venv/bin/python scripts/chat.py --model q05 'Why is the sky blue?'
```

For a larger model and a same-machine CPU baseline, run the following from that directory. An existing checkout can update with `git pull --ff-only` first.

```bash
python3 scripts/desktop.py q15 --compare
.venv/bin/python scripts/chat.py --model q15 'Write a Python function to compute a moving average.'
```

The launcher builds and tests the kernel, downloads pinned weights from Qwen, then sweeps worker counts. It uses the fastest direct setting from that sweep for all methods. Each method generates 64 tokens on each of eight prompts and reports how many sequences match direct decoding. Use `--threads 8` to skip tuning, or pass the winning count to chat with `--threads N`. WSL2 may expose a different core count from Windows. Using every logical CPU can be slower, especially with a mix of performance and efficiency cores.

Results stay in `local-runs/<model>-<timestamp>/`. See `summary.json` for rates and agreement, `workers.csv` for the sweep and `machine.json` for the CPU features and limits. Model weights stay in `models/`. The first run needs Internet access. Use `--offline` to rerun with local dependencies. To update the benchmark table from the reference suite, run `python3 scripts/report.py`. Desktop runs leave it untouched.

For direct greedy decoding on AVX-512 BF16 and VNNI, the standalone `build/qwen` binary also accepts `--screen-head`. This [memory-saving option](results/bf16/head.md) lowered peak resident memory by 69 MiB on Qwen2.5 0.5B and 115 MiB on 1.5B. All 512 generated tokens matched full scoring. Speed varied by model, so full scoring remains the default.

## Benchmark tracker

<!-- begin measurements -->
Warm single-stream CPU inference on an [AMD EPYC 9V74 VM](results/bf16/machine.json) with four workers, a four-CPU quota and 16 GiB RAM. All engines used the same BF16 GGUF, FP16 KV cache, input IDs and greedy selector. The baseline is [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) in native Release mode with zero GPU layers.

### Chat decode

Each trial generates 64 tokens for each of [eight prompts](tests/qwen/prompts.txt). Rates are median generated tokens/s. Direct uses the assembly target alone. Verified adds Q4 draft proposals and full BF16 verification. Gain is the median of paired verified-to-llama.cpp ratios. The last column includes prompt processing for both engines. Setup and tokenization are excluded.

| Model | Trials | llama.cpp | Direct | Verified | Gain | With prompt, llama.cpp → verified |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen2.5 0.5B](results/bf16/q05-chat.csv) | 3 | 30.87 | 42.37 | 62.79 | 2.07× | 29.55 → 57.79 |
| [Qwen2.5 1.5B](results/bf16/q15-chat.csv) | 3 | 13.09 | 20.11 | 32.57 | 2.49× | 12.48 → 28.80 |
| [Qwen2.5 3B](results/bf16/q30-chat.csv) | 3 | 7.61 | 10.40 | 16.92 | 2.22× | 7.24 → 14.93 |
| [TinyLlama 1.1B](results/bf16/tiny-chat.csv) | 3 | 23.70 | 30.11 | 40.35 | 1.62× | 22.15 → 35.81 |

All 512 generated IDs matched llama.cpp in every listed trial. Each run uses the same prompts. The speed gain includes both the kernel and the verification algorithm. The VM is shared and timing varies. See the [pilot runs](results/bf16/pilot/) for earlier measurements on different workloads.

### Accuracy checks

Each test compares every FP32 logit from the uncompressed target, the losslessly packed target and llama.cpp on identical [held-out passages](tests/qwen/validation.txt). The SHA-256 digests match within each model. These short, teacher-forced checks measure numerical agreement. They cannot establish general task accuracy.

| Model | Next-token positions | Correct top choices | Perplexity | Max logit error |
|---|---:|---:|---:|---:|
| [Qwen2.5 0.5B](results/bf16/q05-quality.json) | 416 | 183 | 16.4777 | 0 |
| [Qwen2.5 1.5B](results/bf16/q15-quality.json) | 416 | 200 | 11.3985 | 0 |
| [Qwen2.5 3B](results/bf16/q30-quality.json) | 416 | 210 | 10.7710 | 0 |
| [TinyLlama 1.1B](results/bf16/tiny-quality.json) | 532 | 237 | 12.8317 | 0 |
<!-- end measurements -->

[Method, options and reproducibility](BF16.md) · [Raw BF16 results](results/bf16/) · [Earlier INT8 and Q4 benchmarks](RESULTS.md) · [Published Qwen GPU figures](https://qwen.readthedocs.io/en/v2.5/benchmark/speed_benchmark.html)

## Run Qwen2.5

The manual build below targets Linux x86-64 with AVX-512 BF16, BW, DQ and VL. This build uses AVX-512 VNNI for the draft. On AVX2, FMA and F16C machines substitute `make -j4 qwen-avx2 check-avx2` for the first command or use the desktop launcher above. The commands below use GCC and G++ 14, Make, curl, tar and Python 3.11 or newer. Allow about 8.2 GB for the two checkpoints and their converted copies. The pinned llama.cpp archive supplies the Python GGUF writer. Building llama.cpp itself is optional.

```bash
make -j4 qwen check-bf
python3 -m venv .venv
source .venv/bin/activate
scripts/fetch_reference.sh
python -m pip install .deps/llama.cpp-v1.1.1/gguf-py tokenizers==0.21.4
python scripts/fetch_qwen.py q05 q15
python scripts/chat.py --model q15 --steps 96 'Why does a glass of ice water collect droplets?'
```

For 3B, run `python scripts/fetch_qwen.py q30` and select `--model q30`. The demo uses q05 to suggest tokens for every Qwen size. Pass `--serial` to the Python demo to disable that draft. The engine chooses a thread count from the available CPUs, OpenMP settings and the cgroup v2 quota. Override it with `--threads N`.

## Earlier C runner

The C runner handles quantization, tokenization, RoPE, grouped-query attention, the KV cache, SwiGLU and greedy decoding. Its weight formats and numerical behavior differ from the BF16 runner.

## Run a story model

Linux x86-64, GCC 12 or newer with OpenMP, GNU assembler, Make, curl and sha256sum are needed. I tested GCC 14.2. The download script checks SHA-256 hashes and reuses existing files. Run commands from the project directory.

```bash
make
make check
scripts/fetch.sh
make integration
build/llm models/stories15M.bin models/tokenizer.bin auto 'Once upon a time' 64 1
```

The default build uses native CPU features. Rebuild on each target machine. For a binary that can move across x86-64 CPUs, use `make clean && make ARCH=-march=x86-64`. The CPU feature check still selects assembly when available. Auto selects AVX-512 VNNI, then AVX2, then the portable C INT8 backend. Q4 needs AVX-512 VNNI. FP32 may be faster than the portable fallback.

## Run TinyLlama 1.1B Chat

Conversion requires Python 3 and NumPy. Allow about 9 GB of disk for the download, conversion and both packed copies. The initial download is about 2.2 GB. The converter is specific to this BF16 checkpoint. It interleaves the real and imaginary RoPE coordinates in Q and K and writes the separate classifier. The existing tokenizer uses the same 32,000 IDs and scores, with extra newlines around the BOS and EOS strings.

```bash
scripts/fetch.sh tinyllama
build/llm pack8 models/tinyllama.bin models/tinyllama.q8 4
build/llm pack4 models/tinyllama.bin models/tinyllama.q4 4
```

Packing is optional and refuses to overwrite an existing output. Use Bash for the multiline prompt.

```bash
prompt=$'<|user|>\nWhat is the capital of France?\n<|assistant|>\n'
build/llm models/tinyllama.q8 models/tokenizer.bin auto "$prompt" 48 4
build/llm models/tinyllama.q4 models/tokenizer.bin auto "$prompt" 48 4
```

Choose INT8 for closer agreement with FP32. Q4 reduces traffic and can change the response substantially. Both packed formats keep the input embedding table and normalization weights in FP32. The runner maps packed files read-only. Mapping time excludes page faults on later accesses. Original FP32 files are needed for benchmarks against FP32.

## Interface

```text
build/llm MODEL TOKENIZER [MODE] [PROMPT] [STEPS] [THREADS] [TRIALS]
build/llm pack8|pack4 INPUT_FP32 NEW_FILE THREADS
```

- `auto` uses INT8 for an FP32 checkpoint or the stored precision for a packed file.
- `vnni`, `avx2`, `portable`, `q4` and `fp32` force a backend.
- `bench` and `bench4` compare INT8 or Q4 with FP32. Steps count all positions, including the prompt. Each timed step evaluates all vocabulary logits for one token.
- `prefill` on a packed model compares serial and grouped processing of the supplied prompt. It verifies all K and V entries byte for byte. Steps are ignored in this mode, subject to the context-length check.
- Generation defaults to 64 new tokens, one thread and greedy selection. It stops on BOS, EOS or the context limit. Benchmarks default to five trials. Text goes to stdout, setup and generation timing to stderr.

Use trusted, finite weights in the legacy little-endian llama2.c FP32 format with a matching tokenizer, or the project's CPULLM02 packed format. The runner assumes RoPE base 10000 and RMS epsilon 1e-5. It does not read arbitrary GGUF, Hugging Face or newer llama2.c files directly. It supports dense Llama layers, with no bias, sliding window, mixture of experts or extended RoPE scaling. Chat templates are supplied by the caller.

## How the kernel works

[Assembly](src/dot.S) uses the System V x86-64 ABI and Intel syntax. [The C API](src/kernel.h) exposes packing and projections. A matrix has one output per row. Columns are limited to 65,536 for bounded INT32 accumulation. Use normal FP rounding to nearest, finite neural-network values and Q4 scales representable in FP16. Each caller needs separate scratch and output arrays. The packed weights can be shared.

- **INT8** uses one scale per weight row and one per input vector. The assembly broadcasts four unsigned activation bytes and multiplies them by signed weight bytes with `vpdpbusd`. Starting each accumulator at `-128 * sum(weight_codes)` cancels the input offset. Eight accumulation chains produce 64 outputs without horizontal sums.
- **Q4** fits a scale for each 32 weights, stores it in FP16 and packs two nibbles per byte. A 64-row block occupies 1,152 bytes, or 4.5 bits per weight including scales. Activations are signed INT8. Subtracting eight times the group activation sum corrects the unsigned nibble offset. Group results accumulate in FP32.
- **Prompt processing** reuses each INT8 weight load across four input vectors. Q4 shares unpacked weights between pairs within a four-token block. The causal attention loop processes positions in order. It skips the vocabulary projection for earlier prompt positions.
- **Decode** evaluates one new token at a time. OpenMP divides sufficiently large projections by output tile. Small matrices and extra threads can increase overhead. Benchmark the actual CPU and model.

## Tests and measurements

```bash
make check
make integration
make micro
make sanitize
make integration
make clean && make
scripts/fetch.sh all
scripts/measure.sh
```

The sanitizer target rebuilds with AddressSanitizer and UBSan. On hosts that trace child processes, LeakSanitizer can fail to initialize. In that case use `ASAN_OPTIONS=detect_leaks=0` for the sanitizer and integration commands. Return to the optimized build before measuring. Assembly is checked against independent row-major calculations, with output canaries, tails, signed extremes and comparisons between single and grouped projections.

## Sources

- [Qwen2.5 Instruct 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) and [3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) use their respective model licenses. The 3B release has separate Qwen terms. The [fetcher](scripts/fetch_qwen.py) pins source revisions and SHA-256 digests.
- The native desktop build uses [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) and its [MIT license](https://github.com/ggml-org/llama.cpp/blob/b13171/LICENSE).
- [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) is the optional CPU reference. The implementation of the vector exponential adapts ggml code under its [MIT license](LICENSE.ggml). The repository's [Apache 2.0 license](LICENSE) and third-party licenses are included.

- [Andrej Karpathy's llama2.c](https://github.com/karpathy/llama2.c) supplied the adapted transformer and tokenizer in src/llm.c. See [MIT notice](LICENSE.llama2.c). The reference run.c used here had SHA-256 `9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd`.
- [TinyStories checkpoints](https://huggingface.co/karpathy/tinyllamas) and [TinyLlama 1.1B Chat v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) are third-party weights subject to their respective terms. The source archive excludes weights and tokenizer data.
