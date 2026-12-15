# Reading expert weights from disk

**Use `--weights stream` for Granite MoE on Linux.** When the [pinned package](../../scripts/fetch_desktop.py) has a prepared pack, the Linux launcher now selects it automatically. Only 37.1 MiB of the 577.1 MiB pack holds dense tensors needed by every token. Requesting those pages at startup gives the OS time to bring them in. The model selects its experts as usual, then the runtime requests their projections. No expert is dropped or substituted.

In eight rotating trials per prompt, this reduced median time from process launch to first token on all three prompts. The [short question](read-ahead/short.json) fell from 399 to 311 ms against the previous selective reader. Across matched rounds it finished the 16-token answer **1.16× faster**. On a tiny prompt, the first token arrived earlier but the improvement in completion time was negligible.

## Results

Each cell gives **first token / 16th token** in milliseconds from process launch. Columns use separate runs with the indicated prompt. Medians across eight rounds can differ from the median of the within-round ratios.

| Weight access | [“The”](read-ahead/tiny.json) | [Short question](read-ahead/short.json) | [Python function](read-ahead/code.json) |
|---|---:|---:|---:|
| Packed, ordinary page faults | 547 / 848 | 627 / 834 | 616 / 815 |
| Adaptive, whole pack in background here | 374 / 577 | 394 / 590 | 444 / 668 |
| Previous stream, selected experts only | 277 / 538 | 399 / 613 | 484 / 729 |
| **Stream, dense first** | **187 / 567** | **311 / 534** | **398 / 609** |
| Background worker, demand only | 263 / 568 | 465 / 711 | 386 / 611 |
| Demand plus route history | 189 / 492 | 321 / 646 | 375 / 671 |
| Demand plus next gate | 213 / 576 | 443 / 689 | 373 / 670 |
| Demand plus highest-ranked unseen expert | 185 / 500 | 335 / 578 | 555 / 838 |

| Stream vs previous stream | “The” | Short question | Python function |
|---|---:|---:|---:|
| Median paired first-token speedup | 1.40× | 1.29× | 1.13× |
| Median paired completion speedup | 1.01× | 1.16× | 1.12× |
| Server read MiB before | 488.5 | 557.7 | 555.4 |
| Server read MiB after | 415.7 | 539.4 | 529.6 |
| Warm repeat ms before / after | 185 / 202 | 249 / 252 | 278 / 277 |

Against the previous automatic choice of adaptive access, median paired first-token speedups were 2.19×, 1.21× and 1.18×. Completion speedups were 1.08×, 1.10× and 1.16×. An already warm model can behave differently. The repeat requests show no consistent advantage from prefetching.

## Testing the STBLarge idea

[STBLarge's technical report, §4.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) describes priority scheduling and a limited budget for predicted reads. It studies GPU inference with an SSD expert cache. Here we tested independent CPU code using ordinary memory mappings, page-residency checks and advisory OS calls. [Section 4.4 inspired a separate verification experiment](row-forecast.md).

The [experimental reader](../../src/desktop/expert_reads.hpp) groups projections of a layer. A new routing replaces pending work. Already submitted OS hints may still finish. Demand requests use pieces of at most 256 KiB. In the prediction modes, the caller submits the selected projections first and lets a worker hint up to 512 KiB for a single next expert. A prediction affects only page availability.

The [next-gate predictor](../../src/desktop/read_router.hpp) uses a separate eight-bit approximation of the following layer's routing matrix and a snapshot of the current feed-forward input. AVX-512 VNNI evaluates sixteen candidate scores together. The model still uses its own full gate and exact selected weights. On the shortest prompt, the top guess matched **2,026 of 2,042** actual selections across all launches and repeats. Many of those weights were already present. The median amount hinted for predictions was just 22.5 MiB. History-only guesses matched 4,832 of 5,688 selections and issued zero speculative bytes on the median run.

Restricting guesses to previously unseen experts in the estimated top eight raised speculative hints to 70.5 MiB and reduced accuracy to 1,007 of 1,175. The paired completion speedup over dense-first stream was 1.11× on the tiny prompt, 0.96× on the short question and 0.78× on code. These mixed results keep prediction **opt-in**. A large model that cannot fit in RAM, a different CPU or a different SSD may change that tradeoff.

## What the checks cover

- The Linux test host was an AMD EPYC 9V74 VM with 16 GiB of RAM, three workers on CPUs 0, 2 and 4, context 2,048 and no GPU. It can hold the whole model. Only the prepared pack was advised away before each launch. All 192 launches reported zero resident pack pages before server start. The GGUF, device caches and storage behind the VM could remain warm.
- The runner makes two identical uncached requests per launch and requires matching input and output hashes across modes. All 384 requests matched their respective references. They use raw completions of 16 tokens even after an end token, so they test equal work and do not grade text. A [warm full-score check](read-ahead/checks.json) matched **22,414,680 FP32 logits** in seven weight and prediction configurations. That run issued no speculative reads.
- A [second check with cold pack pages](read-ahead/active.json) used a one-token prefix and 16 singleton inputs. All eight modes started with zero pack pages resident and matched on all **786,480 scores**, inputs and top tokens. The next-gate reader issued 34.5 MiB of forecast hints and matched 279 of 280 guesses. The unseen-expert reader issued 91.5 MiB and matched 164 of 190. Disjoint routes from a multi-token prompt no longer train single-token history. The timings above predate this refinement to the opt-in predictor.
- `/proc/<pid>/io` counts reads charged to the server, which includes reads outside the pack. These figures do not measure physical SSD traffic. Hint counters measure submitted ranges and can count repeated bytes. Forecast counts cover the entire process, including the warm repeat.
- The [scheduler tests](../../tests/expert_reads.inc) cover interrupted queues, delayed callbacks, stale predictions, activation lifetime, demand priority and shutdown. Separate [routing tests](../../tests/read_router.inc) check scalar and AVX-512 scoring. A sanitizer run exercised 50,000 randomized bounded schedules per backend.

## Reproduce on Linux

Close other servers using this pack before `--drop-pack`. The benchmark checks and locks the prepared files and requests eviction of just those files. The lock is advisory. Omit the flag to test the currently cached pages.

```sh
python3 scripts/fetch_desktop.py granite-moe
python3 scripts/prepare_weights.py granite-moe
taskset -c 0,2,4 python3 scripts/bench_reads.py granite-moe --threads 3 \
    --scores-only --steps 16 --drop-pack --out local-runs/granite-scores.json
for prompt in tiny short code; do
    python3 scripts/bench_reads.py granite-moe --threads 3 --mask 0x15 \
        --steps 16 --prompt "$prompt" --rounds 8 --drop-pack \
        --out "local-runs/granite-$prompt.json"
done
```

Each report contains workload text, model and pack SHA-256, the rotation order, resident-page counts, durations, page faults, read bytes, reader statistics and output digests. The [runtime guide](../../DESKTOP.md) lists the controls.

## Reading GPT-OSS without a pack

The [GPT-OSS 20B GGUF](mxfp4.md) takes 11.28 GiB. Each layer selects four of 32 experts per token. The [new reader](../../src/desktop/raw_demand.hpp) uses those actual choices to request the gate, up and down matrices together. The first projection takes priority. The next two skip duplicate hints if the selections agree. A single token uses 1,269,043,200 logical expert bytes across 24 layers. The dense weights add more traffic.

On Linux, the reader checks page residency with `mincore` and issues `MADV_WILLNEED` in ranges covering up to 2 MiB. It borrows only validated CPU mappings during the current graph. Missing projections, an unsupported layout or an unavailable owner fall back to the previous reader. Hints affect only page availability. The runtime keeps the same matrix layout and the model retains every selected expert.

### Initial cold launches

Three rotating rounds per prompt used three CPU workers on the same 16 GiB VM. Each server started with **zero resident GGUF pages** and received the same uncached request twice. The first two timing columns start at launch. Reads are the Linux process's `read_bytes` count through the end of the first request, which includes other files. The last column times the repeat alone. Every one of the 36 requests returned the same eight output IDs as its respective control.

| Prompt | Reader | First token (s) | Finish (s) | Read (GiB) | Warm repeat (s) |
|---|---|---:|---:|---:|---:|
| [The](read-ahead/oss-tiny.json) | Mapped | 4.314 | 6.005 | 10.38 | 0.706 |
| | Per projection | 2.004 | 4.496 | 9.11 | 0.740 |
| | Per layer | 2.251 | 3.782 | 4.99 | 0.756 |
| [Short question](read-ahead/oss-short.json) | Mapped | 4.535 | 5.423 | 10.69 | 1.016 |
| | Per projection | 3.062 | 3.908 | 9.20 | 1.052 |
| | Per layer | 2.241 | 2.956 | 7.10 | 1.239 |

Per-layer hints beat ordinary mapping by **1.51× and 1.82×** for median paired completion time on the two prompts. Against the prior per-projection hints, the corresponding gains were **1.07× and 1.30×**. The per-projection reader reached the first token sooner on the shortest prompt. Warm repeats favored plain mapping on the short question. This is why per-layer hints are opt-in. The GGUF fits in RAM here. Device caches and the host filesystem could stay warm. These measurements cannot predict performance when RAM is exhausted.

### Six-round follow-up

The next run used the same three workers, original GGUF and eight generated tokens. It rotated launch order six times on each of three prompts. The layer reader finished sooner than mapping in **18 out of 18** cold pairs and sooner than the per-projection reader in **15 out of 18**. All 54 servers started with zero resident GGUF pages. The two requests to each server gave 108 matching outputs.

The first three columns show median launch-to-completion times in seconds. The speedups are medians of ratios within each round. The last column compares the second request alone with mapping.

| Prompt | Mapped | Per projection | Per layer | vs mapped | vs projection | Warm vs mapped |
|---|---:|---:|---:|---:|---:|---:|
| [The](read-ahead/oss-repeat-tiny.json) | 5.675 | 4.706 | 3.752 | 1.54× | 1.20× | 0.84× |
| [Short question](read-ahead/oss-repeat-short.json) | 6.634 | 5.821 | 4.354 | 1.51× | 1.44× | 1.10× |
| [Code](read-ahead/oss-repeat-code.json) | 7.039 | 5.392 | 5.076 | 1.40× | 1.05× | 0.85× |

On the code prompt, median process reads fell from 10.77 GiB with ordinary mapping to 8.36 GiB with per-layer hints. Major faults fell from 880 to 174. The first token improved in all 18 cold pairs against mapping. On the one-word prompt the per-projection reader reached the first token sooner in three of the six rounds. The extra checks for missing pages can cost time when data is already cached.

In a [separate warm launch test](read-ahead/oss-warm-short.json), all nine servers started with 2,956,438 GGUF pages resident. The short question finished in 1.970 s with mapping, 1.878 s with per-projection hints and 1.971 s with per-layer hints. These are medians from three rounds. All 18 outputs matched.

### Predicting the next layer during a disk stall

An experimental Linux build tried the idea from [STBLarge §4.3](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) on the mapped GPT-OSS 20B file. When the current layer still had cold expert pages, one worker estimated the next layer's expert scores from the current normalized input. It adjusted the scale for the next normalization weights and included the learned router bias. The forecast only selected ranges for disk advice. The model still ran its own attention, router and expert computations.

Each forecast window was 2 MiB. The reader first requested the current layer's real selection, then spent at most a quarter of that hint volume on the next layer. At the next routing decision it checked both the selected expert and whether all pages were already resident, before asking for the next layer's actual weights.

| Cold replay | Proposed windows | Actually needed | Fully resident when needed | Advice issued |
|---|---:|---:|---:|---:|
| [Observe only](read-ahead/forecast-decode.json) | 105 | 101 | 0 | 0 |
| [Issue early advice](read-ahead/forecast-active.json) | 100 | 98 | 96 | 100 |

These were separate cold starts on three workers. The numbers of opportunities differ because the decision depends on how many pages remain cold. The second run issued 200 MiB of predictive advice. Ordinary layer advice fell from 6,113,457,088 to 5,918,524,544 bytes. This measures page readiness and requests made to Linux. It does not establish an end-to-end speedup or physical SSD traffic.

There is a first-token limitation. In both cold score runs, all 18 first-graph opportunities lacked at least one resident routing or normalization tensor. The [short server check](read-ahead/forecast-short.json) also missed all six first-graph opportunities. Only two windows were proposed later in that request and its repeat. Both were selected. One server pair is insufficient to estimate latency.

All 3,217,408 vocabulary scores in each cold replay matched the published mapped control. The [456-position comparison](read-ahead/forecast-full.json) matched all 91,696,128 scores across mapping, ordinary layer advice, observation and prediction. With the file already resident, the predictor sent no requests. These diagnostics used a development binary and its SHA-256 is included in each report.

### Checking the reader

All **91,696,128 vocabulary scores** on the [456-position input](read-ahead/oss-full.json) matched the [independent unmodified backend](avx512/gpt-oss-20b-layouts.json) on its original GGUF layout. The file was warm. A [cold check](read-ahead/oss-active.json) matched all **3,217,408 scores** after a one-token prefix over 16 singleton steps. The layer reader submitted 5.69 GiB of hints during that check. Both tests compare input and top-token hashes as well as the complete FP32 stream. The timings used an earlier development binary. Each record includes its executable digest.

### Reproduce on Linux

Use the pinned GPT-OSS download. Close other servers using this GGUF before `--drop-gguf`. The [benchmark](../../scripts/bench_gguf_reads.py) verifies file size, SHA-256, owner, link count and identity before advising away its pages. Only that GGUF is affected. The file lock is advisory. Omit the drop option to keep pages in cache.

```sh
python3 scripts/fetch_desktop.py gpt-oss-20b
taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3 --scores full --out local-runs/oss-full.json
taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3 --scores decode --steps 16 --drop-gguf --out local-runs/oss-active.json
for prompt in tiny short code; do
    taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3 --mask 0x15 \
        --prompt "$prompt" --steps 8 --rounds 6 --drop-gguf --out "local-runs/oss-repeat-$prompt.json"
done
taskset -c 0,2,4 python3 scripts/bench_gguf_reads.py --threads 3 --mask 0x15 \
    --prompt short --steps 8 --rounds 3 --out local-runs/oss-warm-short.json
```
