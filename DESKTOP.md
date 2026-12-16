# Offline desktop inference

The desktop build runs text GGUFs on x86-64 with a pinned [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) runtime and handwritten assembly. It uses a local model's tokenizer, chat template, attention, router and sampler. The older [standalone Linux engine](README.md#standalone-qwen25-on-intel-desktops-with-wsl2) is a separate build.

Use the [measured results](results/desktop/README.md) to choose between starting a new process for a question, leaving the model open and reusing a large document. The comparisons cover both CPU and RTX 4090 runs on the same desktop.

**Choose the required guarantee first.** For all original CPU scores, start with ordinary CPU generation or `--exact-pack`. A bounded vocabulary search can omit losing logits on supported greedy requests. A smaller draft head only suggests tokens. The main model verifies the suggestions. Regrouping prompt sums can change the answer. See [the mathematical guarantees](results/desktop/matrix-methods.md) for the distinctions.

## Windows setup

Install Visual Studio with **Desktop development with C++** and a Windows SDK. Run this optional check from the repository root in PowerShell before downloading tools or models.

```powershell
.\scripts\build_desktop.ps1 -CheckCpu
```

The probe uses the x64 compiler alone. It checks AVX2, FMA, F16C, BMI1, BMI2 and Windows support for saving AVX registers. It reports AVX-VNNI and AVX-512 VNNI separately. On CPUs without either feature, quantized products can use upstream AVX2 kernels. The check only establishes instruction support. Model memory, memory bandwidth, core layout and prediction accuracy affect speed. The large-model desktop results here were measured on one i9-13900K with 96 GiB of RAM.

The normal build runs the same check automatically and also needs 64-bit Python 3.11 or newer and Git.

```powershell
.\scripts\build_desktop.ps1
$py = '.\.venv-win\Scripts\python.exe'
.\llmcpu.ps1 inkling2 "Name two reasons a database index can speed up a query."
.\llmcpu.ps1 qwen4
```

The build uses a private Python environment with pinned CMake, Ninja and Zig. MSVC builds the runtime. Zig assembles the Win64 kernels and compiles the separate [AVX-512 attention functions](src/desktop/kv512_external.cpp). If Python is missing from the command path, pass `-Python 'C:\path\to\python.exe'` to the build script. `.\scripts\build_desktop.ps1 -Offline` rebuilds and tests with the tools and sources already installed. The CPU binary detects both VNNI instruction sets at runtime.

**Check the AVX2 fallback on a newer CPU.** After a normal build, the following commands create a separate test runtime in `build/desktop-avx2` and compare its generated tokens with the normal runtime. The test disables both VNNI paths, omits the AVX-512 object and replaces the remaining handwritten VNNI instructions with traps. Both runtimes use the generic worker settings. The model must already be installed. The test uses the optional low-latency files it finds locally.

```powershell
.\scripts\build_desktop.ps1 -Offline -TestAvx2
.\.venv-win\Scripts\python.exe scripts\check_desktop_avx2.py qwen4
```

The launcher looks for exactly one matching file under `models\` and `~\.lmstudio\models\`. A local GGUF path also works. For split models, pass the first shard. Existing LM Studio files and its installation are left alone.

| Alias | GGUF | Source GiB | Optional pack GiB |
|---|---|---:|---:|
| `inkling2` | [Inkling 2 Mini Q4_K_M](https://huggingface.co/lmstudio-community/Inkling-2-Mini-GGUF) | 16.28 | 8.87 |
| `qwen4` | [Qwen4 35B A3B Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), three shards | 30.64 | 16.88 |
| `qwen38` | [Qwen3.8 27B Q4_K_M](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF) | 15.66 | 10.58 |

For a missing model, use the optional one-time fetch. Choose only the packages you need. Check each model's license before distribution. The [fetcher](scripts/fetch_desktop.py) pins revisions and SHA-256 values and can verify a matching existing LM Studio GGUF in place.

```powershell
& $py scripts\fetch_desktop.py qwen4 inkling2
& $py scripts\fetch_desktop.py --offline qwen4 inkling2
& $py scripts\prepare_weights.py qwen4 inkling2
& $py scripts\prepare_weights.py --verify qwen4 inkling2
```

Chat and benchmark commands never fetch a model. They start a private `llama-server` with offline mode, a random API key, one slot, a loopback-only listener, no web UI and no automatic multimodal projector. The CPU command passes `-ngl 0 --device none`. Closing the client stops its server. Keep the interactive process open for follow-ups. Use `/clear` to begin a new conversation, or `/quit` to exit.

**A single switch for warm CPU responses.** Use `--low-latency` to combine the extra operators, available local weight tables, fitted vocabulary screening and target-verified proposals. The launcher prints what it found. It never fetches missing files. A missing draft file selects direct generation. A missing optional table leaves the corresponding weights in their original format. A present but invalid manifest still fails validation.

```powershell
.\llmcpu.ps1 qwen4 --low-latency
.\llmcpu.ps1 inkling2 --low-latency
.\llmcpu.ps1 qwen38 --low-latency
```

This is an opt-in choice for repeated requests. Qwen4 and Qwen3.8 can propose up to 15 neural guesses. Inkling evaluates prefixes of a seven-token block. All three can first look up continuations of up to 511 tokens. The controller can shorten a proposal and the target checks it. Qwen3.8 has its own prediction head. Qwen4 and Inkling look for their optional local heads. No answer-only template, lower-precision prompt accumulation or expert pruning is selected by this flag.

The preset skips automatic drafting when you specify a limit of eight output tokens or less, use a schema, request reasoning, restore a document checkpoint or keep multiple models open. Eight is a conservative startup heuristic. An explicit `--draft` retains its own policy. Reasoning and schema requests skip automatic vocabulary screening. For the original full vocabulary, use `--tuned-ops` alone. The [Qwen4](results/desktop/latency-tuned-qwen4.md), [Qwen3.8](results/desktop/latency-tuned-qwen38.md) and [Inkling](results/desktop/latency-tuned-inkling2.md) comparisons include launch costs and warm runs. Drafting helped with copying and code. On Inkling, direct packing with screening finished the 32- and 256-token log prompts sooner.

**Use the extra CPU kernels together.** The optional `--tuned-ops` switch works with `scripts/local.py`, `scripts/bench_desktop.py` and `scripts/bench_answers.py`. It selects operators for each model on the bundled CPU runtime. It needs no additional model files. Qwen4 gets the transposed verification inputs and long-prompt diagonal packing. Inkling gets the depth mixer, short controller and four-tap convolution. Both get guarded RMS reductions and sequential row reads. Qwen3.8 uses the pipelined state update and grouped attention. Qwen3 0.6B Q8_0 requests [prompt acceleration](#reading-a-long-qwen3-prompt) and [long-context attention](#long-context-qwen3-attention) on AVX-512 VNNI CPUs. Qwen3 4B Instruct requests [the same prompt operations](#reading-a-long-qwen3-prompt) and [paired decoding with prefetch](#qwen3-4b-attention) using mapped weights. For GPT-OSS 20B, `scripts/local.py` requests [selected expert reads](#reading-experts-on-demand) from the original GGUF. The [full settings](scripts/local.py) are also stored with the timing and answer checks. Stock and CUDA control runs retain their own operators.

```powershell
& $py scripts\local.py qwen4 "Explain the difference between a thread and a process." --tuned-ops
& $py scripts\local.py inkling2 --tuned-ops
```

**Use the tested reversible formats together.** For longer conversations try `--exact-pack`. Run the package installation once during setup. The next two commands prepare and verify data from local files. Preparation leaves the original GGUFs intact. Once prepared, the same flag works for a single prompt, interactive chat, `--keep-models` or `--bench`.

```powershell
& $py -m pip install numpy==2.5.5 gguf==0.19.0
& $py scripts\prepare_weights.py qwen4 inkling2 --exact-pack
& $py scripts\prepare_weights.py qwen4 inkling2 --exact-pack --verify
.\llmcpu.ps1 qwen4 "Explain a merge join." --exact-pack
.\llmcpu.ps1 inkling2 --exact-pack --keep-models qwen4
```

Inkling uses compact FP32 words and the joint Q8_0 expert dictionary. Qwen4 uses compact FP32 words and the BF16 tables. These add 1.81 GiB and 0.27 GiB respectively on top of the ordinary packs. Qwen3.8 uses its normal pack and requires no additional files. See the [byte and score checks](results/desktop/reversible.md) and [balanced timing trials](results/desktop/layouts-combined.md). Extra files and startup checks can be a poor trade for a single short response. The flag selects only weight layouts. It does not enable speculative decoding, partial vocabulary scoring or regrouped prompt sums.

To measure your own prompt, use the raw completion benchmark. It warms the server once and returns JSON with token counts, token IDs, text, median time to first token, first visible text, median, p95 and maximum gaps between tokens, full latency and throughput. The output includes the prompt IDs, so keep private runs local.

```powershell
.\llmcpu.ps1 qwen4 "A guide to reading a query plan" --steps 128 --bench 3
```

## Independent prompts

Use [`scripts/batch_prompts.py`](scripts/batch_prompts.py) for independent requests and `scripts/local.py` for a conversation. Rebuild the bundled x86-64 CPU server on [Windows](#windows-setup) or [Linux](#linux-x86-64). The [CPU check](src/desktop/check_cpu.cpp) requires AVX2, FMA, F16C, BMI1, BMI2 and OS support for AVX. The server selects AVX-512 VNNI automatically when available. In PowerShell use `& $py` in place of `python3` for commands on a single line.

Save `tasks.jsonl` as UTF-8 without a byte order mark. Put one JSON object on each line.

```jsonl
{"id":1,"prompt":"Name a type of tree.","steps":12}
{"id":"longer","prompt":"Why does a CPU have a cache?"}
{"prompt":"Give two synonyms for green."}
```

```sh
python3 scripts/fetch_desktop.py granite-moe
python3 scripts/batch_prompts.py granite-moe tasks.jsonl --slots 4 --ctx 512 --steps 64
```

Each line of output contains `id`, `response`, `stop`, `prompt_tokens` and `generated_tokens` in input order. Blank lines are skipped. A missing `id` defaults to the physical line number starting at one. Decoding is greedy. Use `--raw` to skip chat formatting.

A row's `steps` overrides `--steps`, which defaults to 64. Reserve the output budget and two spare positions in each context. With `--ctx 256 --steps 64` the prompt including chat formatting can use up to 190 tokens. An oversized row stops the command. Earlier answers may already have been written.

Omit the file for standard input. **If a producer waits for answers with its pipe still open**, use `--live` on Linux, `--slots 1` or plain prefix reuse. Multiple independent slots without `--live` and queues with `--prefix-window` can stall while waiting for more input.

### Two Qwen2.5 prompts at once

For two independent Qwen2.5 1.5B requests, try `--tuned-ops` with two mapped slots, 256 positions per slot and three workers. Rebuild the bundled server first.

~~~sh
python3 scripts/fetch_desktop.py qwen2.5-1.5b
python3 scripts/batch_prompts.py qwen2.5-1.5b tasks.jsonl \
    --slots 2 --ctx 256 --weights mapped --threads 3 --steps 64 --tuned-ops
~~~

The client requests [split weight streams](#two-simultaneous-qwen25-requests) on AVX-512 VNNI and [shared weights](#sharing-q4_k-weights-on-avx2-and-256-bit-vnni) on the narrower paths. It reports on standard error when the server logged a grouped generation step and a matching kernel. A single question or a reply that ends quickly can leave the slots without overlapping work. For comparison, omit `--tuned-ops` to keep two regular slots. Then change to `--slots 1` to run one request at a time.

The [command comparison](results/desktop/batching/qwen25/two/summary.md) measured median seconds from launching Python through shutdown on the same Linux machine. Two longer requests returned 64 tokens each. Eight shorter requests returned 48 tokens in all, including four end tokens. All three commands matched on text, token IDs, stop conditions and 26,740,736 scores per CPU setting.

| CPU path | Queue | One slot | Two slots | Two tuned | One vs tuned | Two vs tuned | Tuned wins vs two |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 VNNI | Two longer | 6.73 | 5.19 | 4.60 | 1.465× | 1.088× | 5/6 |
| AVX-512 VNNI | Eight short | 4.24 | 4.05 | 4.00 | 1.097× | 1.017× | 4/6 |
| AVX2 | Two longer | 7.14 | 6.06 | 5.47 | 1.259× | 1.102× | 4/6 |
| AVX2 | Eight short | 4.81 | 4.60 | 4.55 | 1.078× | 1.019× | 3/6 |
| 256-bit VNNI | Two longer | 6.64 | 5.78 | 5.05 | 1.327× | 1.168× | 6/6 |
| 256-bit VNNI | Eight short | 4.93 | 4.40 | 4.33 | 1.106× | 1.012× | 3/6 |

Ratios divide the ordinary time by tuned time in each round, then take the median. Values above one favor tuning. The last two columns isolate the kernel change. Moving from one to two slots also lets both requests reuse weights. Each comparison uses all six launch orders. These are three dispatch settings on a single EPYC 9V74. The 256-bit VNNI setting used AVX-512VL.

Use two slots when finishing **both** longer answers matters. On AVX-512, tuning reduced the median time for both answers from 6.73 seconds with one slot to 4.60 seconds, including shutdown. The first complete answer took 4.47 seconds with two tuned slots and 3.28 with one. Compared with two regular slots, tuning won 15 of 18 longer pairs across the three CPU settings. The AVX2 gain varied with launch order. On the shorter queue it won 10 of 18 pairs, with median gains under 2% on every path.

### Four Qwen2.5 prompts at once

For four longer Qwen2.5 1.5B replies, start with four ordinary slots on AVX-512 VNNI. For AVX2 or 256-bit VNNI add `--tuned-ops`. Rebuild the bundled server first. All four requests share the same mapped model and three CPU workers. Each slot can use 256 positions including the prompt and response.

~~~sh
python3 scripts/batch_prompts.py qwen2.5-1.5b tasks.jsonl \
    --slots 4 --ctx 256 --weights mapped --threads 3 --steps 64
~~~

With `--tuned-ops` the client requests [four-input projection](#four-simultaneous-qwen25-requests) on AVX-512 VNNI. When exactly two requests remain, the [two-input path](#two-simultaneous-qwen25-requests) can take over. On AVX2 and 256-bit VNNI the CPU can share a row of weights with two to four requests. The client reports grouped generation and kernel use on standard error. A brief answer can finish before another request starts.

The [whole-command comparison](results/desktop/batching/qwen25/four/summary.md) reports median seconds from launching Python to exit on a single Linux EPYC 9V74. The longer answers reached 64 tokens each. The shorter queue produced 48 tokens in total, including four end tokens. All commands matched the one-slot output bytes and 46,188,544 vocabulary scores in separate checks on each CPU path.

| CPU path | Queue | One | Two tuned | Four | Four tuned | Two tuned vs four tuned | Four vs four tuned | Tuning wins at four |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 VNNI | Four longer | 12.47 | 7.51 | 6.04 | 6.02 | 1.287× | 0.993× | 4/8 |
| AVX-512 VNNI | Eight short | 4.29 | 3.84 | 3.76 | 3.65 | 1.098× | 0.976× | 3/8 |
| AVX2 | Four longer | 12.24 | 9.30 | 9.67 | 7.45 | 1.236× | 1.183× | 8/8 |
| AVX2 | Eight short | 4.81 | 4.72 | 4.41 | 4.16 | 1.176× | 1.068× | 6/8 |
| 256-bit VNNI | Four longer | 11.59 | 8.80 | 7.68 | 6.63 | 1.327× | 1.275× | 7/8 |
| 256-bit VNNI | Eight short | 4.07 | 3.84 | 3.71 | 3.60 | 1.069× | 1.038× | 5/8 |

The ratios compare the two commands within each round, then take the median. Above one favors four tuned slots. The [selection rule](results/desktop/batching/qwen25/four/README.md) checks both queues and launch order. The extra tuning met that rule on AVX2 and 256-bit VNNI. The 256-bit VNNI path used AVX-512VL.

**For the first answer, favor fewer slots.** On AVX-512 VNNI, moving from one ordinary slot to four cut the time for the longer queue from 12.47 to 6.04 seconds. The first complete answer took 5.89 seconds with four slots and 3.23 with one. Adding tuning to four slots won only four of eight longer rounds. On AVX2, the same tuning won all eight longer rounds with a median paired ratio of 1.183×.

### Live input on Linux

Use `--live` for a Linux pipe with two, four or eight independent slots. For example, on a machine with `granite-moe` installed, run this in a Python program from the repository root.

~~~python
import json
import subprocess
import sys

cmd = [sys.executable, "scripts/batch_prompts.py", "granite-moe",
       "--live", "--slots", "4", "--ctx", "256", "--threads", "3"]
with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                      text=True, encoding="utf-8") as client:
    for group in [["What is 6 times 7?"], ["What is a CPU cache?", "What is RAM?"]]:
        for prompt in group:
            print(json.dumps({"prompt": prompt, "steps": 32}), file=client.stdin)
        client.stdin.flush()
        for prompt in group:
            print(json.loads(client.stdout.readline()))
    client.stdin.close()
    if client.wait():
        raise RuntimeError("The batch client failed")
~~~

Flush each complete request or group. Replies stay in input order. A slow early answer can hold up later replies. The reader accepts a last line without a newline at EOF. For an input file, terminal or shared document, omit `--live`.

The [pipe test](results/desktop/batching/live/summary.md) sent 11 questions in five groups. After each of the first four groups, the producer waited for every reply before finishing the next input line. Both AVX-512 and AVX2 matched their respective single-slot output byte for byte. The timing comparison used three Linux workers and included startup and shutdown. Times are medians. Ratios are the median of six paired comparisons, with values above one favoring live input.

| Model | Slots | Serial command | Live command | Command ratio | Live wins | First reply, serial → live |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite | 4 | 2.60 s | 2.39 s | 1.052× | 4/6 | 566 → 583 ms |
| Granite | 8 | 2.60 s | 2.45 s | 1.043× | 4/6 | 566 → 693 ms |
| Qwen3 0.6B | 4 | 4.26 s | 3.69 s | 1.141× | 6/6 | 473 → 508 ms |
| Qwen3 0.6B | 8 | 4.26 s | 3.70 s | 1.182× | 6/6 | 473 → 678 ms |

For bursts, start with four slots. Both live settings finished the remaining work after the first reply faster in all six rounds on both models. One slot gave the lowest median time from launch to the first complete reply on both models.

### Classify messages with fixed labels

Use [`label_prompts.py`](scripts/label_prompts.py) to route messages when you know the allowed labels in advance. Save one JSON object per line in `messages.jsonl`.

~~~json
{"id":"order","prompt":"My package hasn't arrived and tracking hasn't changed in three days.","choices":["Shipping and delivery","Billing and payments","Account settings"]}
~~~

~~~sh
python3 scripts/label_prompts.py qwen2.5-1.5b messages.jsonl --threads 3
~~~

The client also supports `granite-moe` and `qwen3-0.6b`. Omit the file for standard input. Use 2 to 32 distinct labels per line. Each label must contain 1 to 128 printable ASCII characters without leading or trailing spaces. Include an option for unclear cases if appropriate. With no such option, the model must still choose a label. The message itself can use Unicode.

The model sees the message and the choices. A grammar allows only those exact strings. Every choice in this example starts with a different letter, so one generated token is enough to identify the label. For example, if the model produces `Shipping`, the client returns `Shipping and delivery`. `label` holds the complete choice. `model_text` and `generated_tokens` describe only what the model emitted.

When two labels share an opening, the client allows one token more than the longest shared prefix in characters. The limit is fixed before decoding. With shared openings, a token containing several letters may resolve the choice earlier. The client can still generate until that limit or an end token. An end token distinguishes a short label like `Invoice` from `Invoice dispute`. If a truncated response still admits more than one label, the client reports an error. Each message must fit in the 512-position slot including chat formatting, room for the longest answer and two spare positions.

Add `--full` to generate through the end token with the same prompt and grammar. The [sixteen-message test](results/desktop/batching/labels/command/summary.md) covered twelve routing questions and four questions with shared label prefixes. These messages are separate from the [five used to choose the prompt wording](results/desktop/batching/labels/pilot/README.md).

| Model | Correct routes | Correct with shared prefixes | Model tokens, full → short | Command time, full → short | Paired ratio | Shorter wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite | 8/12 | 2/4 | 58 → 23 | 4.06 → 3.51 s | 1.074× | 3/4 |
| Qwen3 0.6B | 10/12 | 4/4 | 54 → 24 | 5.38 → 4.63 s | 1.203× | 3/4 |
| Qwen2.5 1.5B | 10/12 | 4/4 | 54 → 24 | 8.95 → 7.90 s | 1.162× | 3/4 |

Each model chose the same labels in both modes on each CPU path. Every decision made by the shorter command matched the corresponding token and vocabulary scores in full generation. The table shows accuracy on the AVX-512 check and median command times from four pairs on three Linux workers, including startup and shutdown. Paired ratios above one favor the shorter command. Both Qwen models got 14 of these 16 examples right. Granite got 10 right. Accuracy on this small set of hand-written examples may differ from accuracy on your messages.

### Selecting rows from a CSV

If a question names a record, send the matching rows to the model. For example, use [`table_prompts.py`](scripts/table_prompts.py) on this sample of 144 staff records. Run from the project root with `qwen2.5-1.5b` installed.

~~~sh
python3 -BS results/desktop/batching/prefix-blocks/dense/long/focus/table.py example --dest directory-example
python3 scripts/table_prompts.py directory-example/staff.csv directory-example/questions.jsonl \
    --delimiter ';' --key Name \
    --instruction 'Use this staff directory. Match both the name and the branch. Answer with just the requested field.' \
    > directory-example/selected.jsonl
python3 scripts/batch_prompts.py qwen2.5-1.5b directory-example/selected.jsonl \
    --reuse-prefix --ctx 4096 --threads 3 --steps 16
~~~

The formatter indexes one column of a UTF-8 CSV. It looks for complete key phrases in each question, ignoring case. It retains the header, all matching rows in file order and the original question. For example, `Willem Hill` selects his complete row, including the city, team and desk. The model still has to answer the question. Review the generated prompts for unwanted matches. Missing keys stop the command. Omit the questions file to read JSON Lines from standard input.

**This changes what the model sees.** Use `--all-rows` in place of `--key Name` for totals, comparisons across the whole table or a full-context control. Both modes accept quoted fields and embedded newlines. The resulting prompts must fit the chosen context.

The [three-question comparison](results/desktop/batching/prefix-blocks/dense/long/focus/summary.md) includes CSV processing, model startup, generation and shutdown. Both settings allowed prefix reuse. Qwen3 4B also requested `--tuned-ops` in both modes. These are medians of four fresh runs per setting on three Linux workers.

| Model | Full table | Selected rows | Exact answers with full table | Exact answers with selection |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 17.56 s | 2.41 s | 1/3 | 3/3 |
| Qwen3 4B | 41.35 s | 4.99 s | 2/3 | 3/3 |

On 12 other questions with selected rows, Qwen3 returned all 12 fields exactly. Qwen2.5 returned nine exactly and added a field label to the other three.

For exact values, try this alternative `--instruction` in the selection command.

> Find the requested field in the matching row. Return only its exact value, without a field name, label, or explanation.

In a separate [untimed check](results/desktop/batching/prefix-blocks/dense/long/focus/value/summary.md), this fixed all three extra labels. Both models returned 15/15 exact directory values. Those questions informed the wording. On a separate inventory sheet, both models returned 10/10 exact values with this instruction. Only the directory had a comparison between instructions.

### Short queues

Slots share one model and CPU pool. Each has its own attention cache. The default is four slots, 512 tokens per slot and `--weights repack`. One, two and four slots support 256 or 512 tokens and can also use `--weights mapped` to read the GGUF in place.

| Model | Short queues, slots | [Prefix modes](#shared-documents), tokens per request |
| --- | --- | --- |
| `granite-moe` | 1, 2, 4, 8 | 2,048 or 4,096 |
| `qwen3-0.6b` | 1, 2, 4, 8 | 2,048, 4,096 or 8,192 |
| `qwen2.5-1.5b` | 1, 2, 4 | 2,048 or 4,096 |
| `qwen3-4b` | Prefix modes only | 2,048 or 4,096 |
| `gpt-oss-20b` | [Prefix modes only](#gpt-oss-queues) | 2,048 |

Choose workers with `--threads` and an optional hexadecimal `--mask`. Parallel Granite supports up to 16 workers and parallel Qwen2.5 up to 64. Keep these settings and the weight layout fixed when comparing answers. The client checks the model, slot layout and requested server policy before submitting work.

**Eight slots** use repacked Granite or Qwen3 0.6B. With `--slots 8`, specify `--ctx 256`. Try this [24-prompt queue](results/desktop/batching/eight/raw-commands/summary.md) on Linux. Change `--slots 8` to `--slots 4` for comparison.

```sh
python3 -BS results/desktop/batching/eight/raw-commands/archive.py --stdin | \
    python3 -X utf8 scripts/batch_prompts.py granite-moe --raw --slots 8 --ctx 256 --steps 7 --threads 3
```

The [combined launcher checks](results/desktop/batching/rebuild83/summary.md) and [eight-slot replays](results/desktop/batching/rebuild85/summary.md) compare scores and command output. Timings below come from separate Linux CPU studies.

In [eight rounds with three workers](results/desktop/batching/README.md), four slots improved queue throughput over one by 24% on Granite, 49% on Qwen3 0.6B and [54% on Qwen2.5 1.5B](results/desktop/batching/qwen25/README.md).

In a [16-request study](results/desktop/batching/eight/release/summary.md), eight slots finished sooner than four in all six rotations. The study used three workers on a running server and fixed the output at 184 tokens per queue. Early stops can leave fewer requests to group. First-token times start at request submission.

| Model | Median paired speedup, 8 vs 4 | Median first token, 4 slots | Median first token, 8 slots |
| --- | ---: | ---: | ---: |
| Granite | 1.17× | 199 ms | 314 ms |
| Qwen3 0.6B | 1.11× | 259 ms | 494 ms |

### Grouping active slots

When replies finish at different times, active slots can be separated by empty ones. Use `--slot-gaps` to let the server process those requests together. Each keeps its own attention cache. Rebuild the bundled server first.

~~~sh
python3 scripts/batch_prompts.py granite-moe tasks.jsonl --slot-gaps
~~~

This selects eight slots, 256 positions per slot, three CPU workers and repacked weights. It supports `granite-moe` and `qwen3-0.6b` with independent prompts. The client reports on standard error whether the server used indexed attention. Short queues can finish without needing it. For comparison, replace `--slot-gaps` with `--slots 8 --ctx 256 --threads 3 --weights repack`.

The [running server](results/desktop/batching/eight/gaps/command/summary.md) and [complete command](results/desktop/batching/eight/gaps/command/cli/summary.md) tests each used 32 chats with different answer limits on Linux. The command includes launch, ordered output and shutdown. Times are medians. Each ratio compares ordinary to indexed time within pairs. Values above one favor indexed attention.

| Model | Server ratio | Server wins | Ordinary command | Indexed command | Command ratio | Command wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite | 1.031× | 5/6 | 5.74 s | 4.57 s | 1.212× | 4/4 |
| Qwen3 0.6B | 1.070× | 4/6 | 7.51 s | 7.43 s | 1.049× | 3/4 |

On the running Granite server, grouping won five of six pairs. The separate median times were 4.16 s for ordinary slots and 4.22 s for indexed slots. Taking the ratio within each pair gives a different result from comparing the two medians.

The Qwen3 command result varied with launch order. Its paired ratio was 1.091× when ordinary slots ran first and 0.955× in the reverse order. Compare both settings on your queue.

On both AVX-512 VNNI and AVX2, the score checks matched the one-slot reference for that CPU path. The separate command check compared every output line, including all IDs, text, counts and stopping reasons.

### Shared documents

Create `questions.jsonl` in the same format. Repeat the shared document first in each prompt and put the changing question last. Both prefix modes require mapped weights and default to one slot with 2,048 positions. For interactive questions about several documents, you can [keep four prompt histories](#four-prompt-histories). Each invocation starts with an empty cache.

```sh
python3 scripts/fetch_desktop.py qwen3-0.6b
python3 scripts/batch_prompts.py qwen3-0.6b questions.jsonl --reuse-prefix --steps 16
python3 scripts/batch_prompts.py qwen3-0.6b questions.jsonl --recompute-prefix --steps 16
```

`--reuse-prefix` saves matching 256-token blocks from the preceding **prompt** in the selected slot. The last token of each prompt and all previous answers are excluded. On Qwen3 and Granite, identical 768-token prompts reuse 512 tokens. Two 769-token prompts sharing the first 768 reuse all 768. The client checks the server's count. `--recompute-prefix` processes each prompt from scratch.

For `qwen2.5-1.5b` and `qwen3-4b`, use the mapped Q4_K_M files from `scripts/fetch_desktop.py`. Both support complete blocks at 2,048 or 4,096 tokens. At 4,096, the client selects three CPU workers and requires complete blocks. Qwen3 4B requires a prefix mode in this client. For several documents, see [interleaved documents](#interleaved-documents). Omit `--answer-only` for both models.

```sh
python3 scripts/batch_prompts.py qwen2.5-1.5b questions.jsonl --reuse-prefix --threads 3 --steps 16
python3 scripts/batch_prompts.py qwen3-4b questions.jsonl --reuse-prefix --threads 3 --steps 16
```

In the [fixed-length comparison](results/desktop/batching/prefix-blocks/dense/combined/serve/summary.md), both models reused 1,024 of 2,225 input tokens. With three workers on Linux, median time for the three questions fell from 11.23 to 6.30 seconds on Qwen2.5 and from 29.86 to 18.34 on Qwen3 4B. All eight pairs favored reuse. Each question had four output tokens. This includes tokenization and the first uncached request on a running server. The [chat comparison](results/desktop/batching/prefix-blocks/dense/combined/chat/summary.md) checked natural stops and an unrelated question between repeated lookups.

For a longer document, use these commands with the same file. To compare with processing every question from scratch, use `--recompute-prefix` and omit `--tuned-ops`.

```sh
python3 scripts/batch_prompts.py qwen2.5-1.5b questions.jsonl --reuse-prefix --ctx 4096 --steps 16
python3 scripts/batch_prompts.py qwen3-4b questions.jsonl --reuse-prefix --ctx 4096 --steps 16 --tuned-ops
```

In [three questions about a six-branch directory](results/desktop/batching/prefix-blocks/dense/long/summary.md), each follow-up skipped at least 2,048 prompt tokens. The table shows median times across four pairs on running servers. The queue includes the uncached first question. Follow-ups add the two waits for a first token. Each answer was fixed at four tokens.

| Model and settings | Whole queue from scratch | Whole queue with reuse | Faster pairs | Follow-ups from scratch | Follow-ups with reuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B, reuse | 40.67 s | 15.90 s | 4/4 | 27.08 s | 1.98 s |
| Qwen3 4B, reuse and tuned attention | 116.23 s | 38.22 s | 4/4 | 76.60 s | 4.30 s |

The Qwen3 4B result combines both changes. The score checks also tested reuse alone. All settings matched fresh requests on each CPU path, including AVX2. In a separate [ordinary chat test](results/desktop/batching/prefix-blocks/dense/long/chat/summary.md), both commands for each model returned identical answers. Across the six questions, 6 stopped naturally and 3 matched the directory entry exactly.

For [eight directory questions](results/desktop/batching/prefix-blocks/release/README.md), reuse cut median time for the whole queue from 38.23 to 9.56 seconds on Qwen3 and 25.38 to 8.74 on Granite. These tests used a running server, three workers and eight forced output tokens per question. See also [chat and natural stops](results/desktop/batching/prefix-blocks/release/commands/README.md).

For longer documents try `--ctx 4096` on Granite or Qwen3 0.6B or `--ctx 8192` on Qwen3 0.6B. Larger caches need more RAM. At 4,096 positions, reuse cut the number of prompt tokens evaluated for [three Granite questions](results/desktop/batching/prefix-blocks/long/requests/summary.md) from 9,559 to 3,415.

```sh
python3 scripts/batch_prompts.py granite-moe questions.jsonl --reuse-prefix --ctx 4096 --steps 16
python3 scripts/batch_prompts.py qwen3-0.6b questions.jsonl --reuse-prefix --ctx 8192 --steps 16
```

#### Tuned attention for shared documents

For long documents on AVX-512 VNNI CPUs, try the following with the same JSON Lines file.

```sh
python3 scripts/batch_prompts.py qwen3-0.6b questions.jsonl \
  --reuse-prefix --tuned-ops --threads 3 --ctx 8192 --steps 16
```

Use one mapped slot and three workers. Choose 2,048, 4,096 or 8,192 positions for `qwen3-0.6b`. Choose 2,048 or 4,096 for `qwen3-4b`. The client can also use `--tuned-ops` with `--recompute-prefix`. Omit `--prefix-window` and `--partial-prefix`. The output stays in input order. At shutdown, standard error lists the operations that ran. The prompt and decode kernels check the CPU and input shape separately. The preset requires the key at position 2,049 to be visible for paired decoding.

The [three-question comparison](results/desktop/batching/prefix-blocks/tuned/summary.md) measured queue time on a running Linux server. Both settings reused the same 256-token blocks. Each queue included the first uncached request, with eight generated tokens per question on 0.6B and four on 4B. Times are medians of four runs.

| Model | Context | Reuse | Reuse with tuned attention | Tuned wins |
|---|---:|---:|---:|---:|
| Qwen3 0.6B | 4,096 | 25.87 s | 19.38 s | 4/4 |
| Qwen3 0.6B | 8,192 | 57.28 s | 34.37 s | 4/4 |
| Qwen3 4B | 2,048 | 21.68 s | 20.13 s | 4/4 |

At 8,192 positions, the two follow-up waits for the first token fell from a combined 4.22 seconds to 2.15. At 4,096 positions, the speedup came from the first question. The follow-up waits increased slightly, from 2.49 to 2.58 seconds in total.

In separate score checks, both settings returned identical IDs and vocabulary scores on all three workloads with automatic CPU selection and again with AVX2. These are fixed-length tests. The [combined launcher check](results/desktop/qwen-commands/README.md) also runs the ordinary 4B client.

#### Partial blocks on Qwen3

For a prefix ending between blocks, try `--partial-prefix`. It requires the bundled Qwen3 0.6B Q8_0 file, `--reuse-prefix` and 2,048 positions. It selects three workers. Leave `LLMCPU_AVX512` and `LLMCPU_VNNI` unset for automatic dispatch or set both to `0` for AVX2. The [eligibility rules](results/desktop/batching/prefix-blocks/partial/qwen/README.md#eligibility) allow extra groups of 16 matching tokens when both remaining chunks fit one block and keep the same attention calculation.

```sh
python3 -BS results/desktop/batching/prefix-blocks/partial/qwen/cli/example.py chat | \
    python3 scripts/batch_prompts.py qwen3-0.6b --reuse-prefix --partial-prefix --threads 3 --steps 8
```

Omit `--partial-prefix` to compare. On these [eight chat questions](results/desktop/batching/prefix-blocks/partial/qwen/cli/summary.md), the experimental mode sped up the complete command by 1.44× over full blocks alone (median of four pairs). Both modes returned identical answers. Only two matched the requested field exactly.

#### Partial blocks on Qwen2.5 and Qwen3 4B

For the mapped Q4_K_M files, add `--partial-prefix` when consecutive questions share most of the same document. Both commands use one slot, three CPU workers and a 2,048-token context. Omit `--prefix-window` and `--tuned-ops`.

```sh
python3 scripts/batch_prompts.py qwen2.5-1.5b questions.jsonl --reuse-prefix --partial-prefix --steps 16
python3 scripts/batch_prompts.py qwen3-4b questions.jsonl --reuse-prefix --partial-prefix --steps 16
```

The server first reuses whole 256-token blocks. If both prompts end in the next block, it can reuse groups of 32 more IDs while leaving at least 64 positions to evaluate in each prompt. This keeps both prompts on the same attention path. The server excludes all previous answers.

For [three questions on one directory](results/desktop/batching/prefix-blocks/dense/partial/summary.md), this reduced work from 1,201 to 881 prompt tokens. The running server generated four tokens per answer. Median queue time fell from 7.86 to 5.46 seconds on Qwen2.5 and from 19.52 to 16.14 on Qwen3 4B. All eight pairs favored the extra reuse. The initial, uncached wait varied even though both modes evaluated the same prompt. It increased from 11.27 to 11.78 seconds on 4B.

The [boundary checks](results/desktop/batching/prefix-blocks/dense/partial/edges/summary.md) matched full recomputation on both models under automatic CPU selection and AVX2. In a separate [chat check](results/desktop/batching/prefix-blocks/dense/partial/chat/summary.md), both models returned four correct answers, stopped naturally and produced identical JSON Lines output in both modes. A short unrelated question between lookups prevented the next lookup from reusing the directory.

#### Interleaved documents

Use `--reuse-prefix --prefix-window 8` to group questions by document on Qwen3 0.6B, Granite, Qwen2.5 1.5B or Qwen3 4B. Each row still needs the full document. Try the [eight-question example](results/desktop/batching/prefix-blocks/window/commands/README.md) on Linux. Omit `--prefix-window 8` to compare with input order.

```sh
python3 results/desktop/batching/prefix-blocks/window/commands/archive.py --stdin | \
    python3 scripts/batch_prompts.py qwen3-0.6b --raw --steps 8 --threads 3 --reuse-prefix --prefix-window 8
```

Choose 4 to 64 rows per window. The client sends the first answer before reading the rest, then groups work and buffers replies for delivery in input order. A full window keeps its last request in place, even if the file ends there. Try `--prefix-window 9` on the eight rows above to end with a [short window](results/desktop/batching/prefix-blocks/window/tail/second/README.md). Its last request can move to save prompt work, [including with partial reuse](results/desktop/batching/rebuild89/summary.md). Compared with keeping both endpoints fixed in the same mode, no extra requests run ahead of the second answer. Timing can still vary.

With `--prefix-window 8`, grouping this [plain-text queue](results/desktop/batching/prefix-blocks/window/commands/summary.md) cut median command time including startup from 35.08 to 18.77 seconds on Qwen3 and from 25.64 to 14.46 seconds on Granite. The second answer took longer on both. [Score checks](results/desktop/batching/prefix-blocks/window/scores/summary.md) matched fresh computation and [rebuilds](results/desktop/batching/prefix-blocks/window/rebuild/README.md) covered AVX-512 VNNI and AVX2.

On the same eight questions, [setting the window to 16](results/desktop/batching/prefix-blocks/window/tail/second/summary.md) let the client see the end of the file and move the last question. The second answer arrived sooner in all eight pairs. Its median wait from launch fell from 13.30 to 8.10 seconds on Granite and from 17.93 to 11.59 on Qwen3. Later answers could take longer. The whole command finished sooner in three of four Granite pairs and two of four Qwen3 pairs. A larger window can delay answers on a pipe that stays open.

On Qwen2.5 1.5B and Qwen3 4B, use complete blocks with `--reuse-prefix`. Omit `--tuned-ops` and `--partial-prefix` when grouping. To run a sample with the smaller model, use the following command.

~~~sh
python3 -BS results/desktop/batching/prefix-blocks/dense/window/window.py questions | \
    python3 scripts/batch_prompts.py qwen2.5-1.5b --threads 3 --ctx 2048 --steps 16 \
        --weights mapped --reuse-prefix --prefix-window 8
~~~

The [eight chat questions](results/desktop/batching/prefix-blocks/dense/window/summary.md) alternate between three directories. The table counts reused prompt tokens and gives median elapsed times across four paired launches on three Linux workers. The whole command includes startup and shutdown. The last two columns show how long the second answer took from launch. Even when the queue finishes sooner, grouping can delay an early answer.

| Model | Reused in order | Reused grouped | In order | Grouped | Grouped wins | Second in order | Second grouped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 768 | 5,120 | 48.84 s | 24.62 s | 4/4 | 11.82 s | 22.67 s |
| Qwen3 4B | 768 | 5,120 | 133.16 s | 67.91 s | 4/4 | 33.88 s | 63.03 s |

Both schedules matched on output bytes, token IDs and vocabulary scores at 2,048 positions and in a shorter four-question queue at 4,096 positions. The checks used both AVX-512 and AVX2. In the [directory check](results/desktop/batching/field-accuracy.md), Qwen2.5 returned five of the eight requested fields exactly. Qwen3 returned all eight.

#### Four prompt histories

If you switch among documents and need each answer before asking the next question, use `--reuse-prefix --slots 4` on Linux x86-64. This works with `granite-moe`, `qwen3-0.6b`, `qwen2.5-1.5b` and `qwen3-4b`. Rebuild the bundled server and try the example below. Use `--slots 1` for comparison.

~~~sh
python3 -BS results/desktop/batching/prefix-blocks/interleaved/holds.py questions | \
    python3 scripts/batch_prompts.py qwen3-0.6b --reuse-prefix --slots 4 \
        --threads 3 --ctx 2048 --weights mapped --steps 16
~~~

Send a complete prompt including the document on each line. Flush the line if you are writing from another program. The client runs one question at a time. It compares blocks of 256 prompt tokens and can put a new document in a free slot even if the opening section matches. On a miss with all slots occupied, it replaces the least recently used history. Omit `--live`, `--prefix-window`, `--partial-prefix` and `--tuned-ops`.

**Allow memory for four caches.** Each slot holds up to 2,048 positions. The server requests Linux pages as needed. All four histories together can use four times the space of one full KV cache.

The [eight-question comparison](results/desktop/batching/prefix-blocks/interleaved/summary.md) alternated among three documents on three CPU workers. Each arrow compares one history with four. Times are medians across four pairs, measured from launch. Peak memory comes from the separate AVX-512 score check and includes the whole server. Both AVX-512 and AVX2 matched their respective single-slot vocabulary scores and answers. A separate check filled all four slots and introduced a fifth document.

| Model | Prompt tokens reused | First reply | Through exit | Four faster through exit | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Granite | 768 → 5,120 | 4.51 → 4.15 s | 32.24 → 19.30 s | 4/4 | 935 → 1,017 MiB |
| Qwen3 0.6B | 768 → 5,120 | 6.13 → 6.24 s | 40.75 → 21.64 s | 4/4 | 910 → 1,053 MiB |

The first three questions each introduced a document. The second reply took longer with four histories, from 8.16 to 8.44 seconds on Granite and from 10.44 to 12.21 seconds on Qwen3. The savings came when later questions returned to those documents.

**Check answer quality separately.** In the [field check](results/desktop/batching/field-accuracy.md#one-question-at-a-time), Granite returned none of the eight requested fields exactly. Qwen3 0.6B returned two. Both cache sizes preserved the same errors. For lookups by name, try [selecting matching rows](#selecting-rows-from-a-csv) first.

##### Four histories on dense Qwen

For either mapped Q4_K_M file, repeat the preceding example with `qwen2.5-1.5b` or `qwen3-4b`. Use three workers and 2,048 positions per history. Four full KV caches can take 224 MiB on Qwen2.5 and 1,152 MiB on Qwen3 4B, in addition to model and working memory.

In the [dense Qwen test](results/desktop/batching/prefix-blocks/interleaved/dense/summary.md), four histories reused 5,120 input tokens across eight questions, up from 768 with one history. The program waited for each complete reply before sending the next question. Times include startup and show the medians of four pairs. Each arrow compares one slot with four. Peak memory covers the entire server during the separate AVX-512 checks.

| Model | First reply | Second reply | Through exit | Paired ratio | Four faster through exit | Peak memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 7.72 → 7.03 s | 13.48 → 13.28 s | 51.29 → 25.54 s | 1.992× | 4/4 | 1,101 → 1,142 MiB |
| Qwen3 4B | 19.81 → 20.39 s | 33.84 → 38.43 s | 135.85 → 67.64 s | 1.982× | 4/4 | 2,771 → 2,953 MiB |

The paired ratio divides the time through exit with one slot by the time with four slots in each pair, then takes the median. Four histories took longer to deliver the second reply in three of four pairs on each model. They saved time on later questions when a document came up again.

Both settings matched the [earlier single-slot answers](results/desktop/batching/field-accuracy.md#grouped-questions) and vocabulary scores. The checks cover AVX-512 and AVX2 separately. Qwen2.5 returned five of eight fields exactly and Qwen3 returned all eight. If the documents rarely repeat, one slot can save memory.

#### GPT-OSS queues

Use the [11.28 GiB GPT-OSS 20B model](#gpt-oss-20b) with `--reuse-prefix` or `--recompute-prefix`. Both select the required single mapped 2,048-token slot. Use 1–16 workers. Omit `--prefix-window` and `--partial-prefix`.

```sh
python3 scripts/fetch_desktop.py gpt-oss-20b
python3 scripts/batch_prompts.py gpt-oss-20b questions.jsonl --reuse-prefix --threads 3 --steps 96
python3 scripts/batch_prompts.py gpt-oss-20b examples/gpt-oss-fact.jsonl --reuse-prefix --threads 3 --answer-only
```

- [**Ordinary chat**](results/desktop/batching/prefix-blocks/gpt-oss/answers/summary.md) returns only the final answer. Use `response` when `answer_status` is `complete`. Otherwise `response` is `null` and the status is `limit`, `unexpected_stop`, `unexpected_channel` or `empty`. `generated_tokens` counts channel markers and intermediate tokens too. Raise the row's `steps` if it reaches the limit.
- **`--answer-only` changes the prompt** to start directly in the final channel. This can affect accuracy. The [same status checks](results/desktop/batching/prefix-blocks/gpt-oss/answer-cli/summary.md) apply. The [pickup example](examples/gpt-oss-fact.jsonl) sets its own eight-token limit.
- **`--raw`** returns unparsed text without `answer_status`. It can include non-final text. It cannot be combined with `--answer-only`.

For a cold launch on Linux, try requesting each layer’s selected experts together. Rebuild the bundled server and compare with the same command without `--tuned-ops`.

~~~sh
python3 scripts/batch_prompts.py gpt-oss-20b questions.jsonl --reuse-prefix --threads 3 --steps 96 --tuned-ops
~~~

This mode uses three workers and the original GGUF. The client selects `stream-gguf` internally, checks server support and reports reader coverage on standard error. It also works with `--recompute-prefix`.

The [cold-start test](results/desktop/batching/prefix-blocks/gpt-oss/layer-queue/summary.md) requested an arithmetic answer and three directory lookups. Only the start of the queue had zero model pages resident. Each follow-up reused 256 tokens. Times are medians from four paired launches per setting. The first answer includes server setup. The follow-ups measure additional time after the first directory answer. The queue includes shutdown. A paired ratio above one favors selected reads.

| Interval | Ordinary mapping | Selected reads | Paired ratio | Selected wins |
| --- | ---: | ---: | ---: | ---: |
| First answer | 9.48 s | 7.66 s | 1.223× | 3/4 |
| Two follow-ups | 12.23 s | 7.77 s | 1.641× | 4/4 |
| Whole queue | 34.37 s | 27.78 s | 1.215× | 4/4 |

For the [sliding cache](results/desktop/batching/prefix-blocks/gpt-oss/ring/summary.md), count the previous prompt tokens after the last shared block plus all but the last generated token. By default the server recomputes the prompt if the sum exceeds 256. In [four paired trials](results/desktop/batching/prefix-blocks/gpt-oss/integrated/summary.md), reuse reduced median time for three chat requests from 23.15 to 14.36 seconds on a running server, including the first uncached question. Most of the saving came from processing less input.

##### Keep a longer GPT-OSS prefix

With `--reuse-prefix`, add `--extend-rewind` to keep a shared prefix after a longer answer. Rebuild the bundled server and try this example on Linux.

~~~sh
python3 -BS results/desktop/batching/prefix-blocks/gpt-oss/extended/rewind.py questions | \
    python3 scripts/batch_prompts.py gpt-oss-20b --reuse-prefix --extend-rewind \
        --threads 3 --steps 96
~~~

This helps when the retained prefix ends at a multiple of 512 tokens and the previous prompt has at most 256 tokens after that point. The server can discard up to 384 positions, counting both that suffix and all but the previous answer's last token. It checks that at least 128 preceding positions still occupy the required cache locations. Other block boundaries keep the 256-position limit.

The [four-question test](results/desktop/batching/prefix-blocks/gpt-oss/extended/summary.md) started with a short arithmetic question. Then it asked three arithmetic questions after the same fictional directory. Each directory prompt used 767 tokens. Ordinary reuse started over for every question. Extended reuse skipped 512 tokens twice. Both commands returned the four expected numbers and matched on vocabulary scores within each CPU path. These questions test arithmetic and cache reuse. They do not measure directory lookup accuracy.

The table gives median times on three Linux CPU workers and the median ratio within pairs. The whole command includes startup and shutdown. Between 9.02 and 9.17 GiB of the 11.28 GiB file were [in memory at launch](results/desktop/read-ahead.md#reusing-gpt-oss-when-only-part-of-the-file-fits). Neither setting requested extra expert reads.

| Interval | Ordinary | Extended | Paired ratio | Extended wins |
| --- | ---: | ---: | ---: | ---: |
| Warm-up question | 13.89 s | 17.90 s | 0.832× | 2/4 |
| First question after the directory | 39.09 s | 39.51 s | 0.937× | 1/4 |
| Next two questions | 77.97 s | 40.45 s | 1.943× | 4/4 |
| Whole command | 130.65 s | 100.51 s | 1.325× | 4/4 |

## Fast paths

**Switch between models in RAM.** This desktop has room for three CPU servers. When all three have prepared weights and no draft is enabled, the servers start in parallel. The launcher handles conversation turns one at a time. Type `/model inkling2`, `/model qwen38` or `/model qwen4` to switch. Each has its own conversation and live prefix cache. `/clear` applies to the current conversation. The OS can evict mapped pages if available RAM drops.

```powershell
.\llmcpu.ps1 qwen4 --keep-models inkling2 qwen38
```

The smaller downloads work with `--keep-models` too. Choose files that fit in RAM together. Each model keeps its own context. In the example below, type `/model danube3-0.5b-q5`, ask a question, then type `/model smollm2-135m` to return to your first chat. The `/clear` command resets only the active chat.

```sh
python3 scripts/fetch_desktop.py smollm2-135m
python3 scripts/fetch_desktop.py danube3-0.5b-q5
python3 scripts/local.py smollm2-135m --keep-models danube3-0.5b-q5 --weights mapped --ctx 2048
```

On Linux, the bundled CPU launcher now [parks idle workers](results/desktop/idle.md) when keeping multiple models open. It waits until all slots finish a reply, so polling stays enabled between tokens. Set `LLMCPU_IDLE_PARK=0` to retain the earlier behavior, or `LLMCPU_IDLE_PARK=1` for separate CPU chats sharing the same cores. A single active model, a separate draft context and simultaneous requests have different scheduling costs.

**Start with the defaults.** The model stays at its original quantization. The launcher uses the prepared layout when available. On this Windows i9-13900K it checks the L2 sharing masks before applying the measured settings.

Other processors start with up to eight unpinned workers for generation and prompt processing. The same fallback applies when Windows cannot report the processor name or cache layout. Explicit `--threads` and `--batch-threads` counts take precedence. Use your own prompt with `--bench 3` to compare worker counts on your machine.

**Find worker settings on this machine.** The [CPU tuner](results/desktop/workers/README.md) tests up to four settings for one model and weight layout. It prints flags for `scripts/local.py` and leaves your defaults unchanged. It checks the delivered token IDs on every request. Different worker counts can change floating-point reductions. A setting that changes an answer in the search cannot win.

```sh
python3 scripts/tune_workers.py qwen3-0.6b --weights mapped --out local-runs/workers.json
```

Run the search on an idle machine with the CPU allowance you expect to use. The optional JSON report needs a new file name. For longer answers add `--steps 64`. The [replay and confirmation commands](results/desktop/workers/README.md#run-on-your-computer) use fresh prompts to compare a candidate with the default. Test the suggested flags on your own workload before relying on them.

- On Windows x64 with one processor group, the launcher caps automatic worker counts to the logical processors available in both the process affinity and any selected mask. This includes the i9 preset's draft workers. Automatic i9 pinning requires every processor in the preset mask to be available. If Windows reports multiple groups or cannot provide a process mask, the launcher skips automatic pinning and can still use an explicit mask to limit the count.
- On Linux the launcher caps automatic pools by the available CPUs, physical cores reported in the affinity set, any selected mask and the visible cgroup v2 CPU quota rounded up. See the [Linux worker sweep](results/desktop/avx512.md#worker-count).

| Model | Generation | Prompt processing | Expert rows reused per worker |
|---|---|---|---:|
| Inkling 2 Mini | 8 performance cores | 24 physical cores at 160 tokens and up | 8 |
| Qwen4 35B A3B | 8 performance cores | 24 physical cores at 192 tokens and up | 32 |
| Qwen3.8 27B | 12 workers | 24 physical cores at 2 tokens and up | — |

Override CPU placement with `--threads`, `--mask`, `--batch-threads`, `--batch-mask` and `--batch-min`. Use `--mask 0` for OS scheduling. The affinity masks depend on processor numbering. `--expert-rows` changes the number of neurons per queued task. Within a task, `--expert-strip` controls how many rows to revisit for consecutive tokens routed to the same expert. `--matrix-rows` changes the task size for supported row-major dense products. Zero disables the corresponding subdivision.

**Avoid extra workers on Linux.** A pool with more workers than logical CPUs in its mask can spend most of its time spinning. The bundled CPU launcher now lets those workers sleep at internal barriers. If Linux may narrow a shared mask, the pool checks the actual CPU count after binding. With no mask it uses inherited affinity. Two workers still performed best in the [two-CPU stress test](results/desktop/linux-waits.md). Set `LLMCPU_SYNC=0` for the original barrier or `LLMCPU_SYNC=4 LLMCPU_SYNC_SPINS=0` to request immediate sleep.

**Run more than one CPU session on the same cores.** On Windows, use the same `--share-cores` number in each cooperating terminal. Workers on overlapping affinity masks can spend seconds waiting for their teammates to get CPU time. With this option, a server waits before it wakes its workers for a multi-threaded graph. Each server keeps its own prompts, model state and token history.

```powershell
# In the first terminal
.\llmcpu.ps1 qwen4 --low-latency --share-cores 1
# In a second terminal
.\llmcpu.ps1 inkling2 --low-latency --share-cores 1
```

The group number can be 1 through 9. It selects a Windows session-local mutex. Different numbers can run concurrently, which is useful on disjoint CPU masks. Both idle pools use zero polling. The mutex is released at the end of a graph, including failed graphs. If the owner exits unexpectedly, the next server can continue. A failed or 30-second wait disables coordination on that pool. An unrelated application or a server without this flag can still compete for CPU time.

In the [two-session Qwen4 test](results/desktop/overlap-qwen4.md), two simultaneous short requests finished in 0.409–0.421 s with a shared group. Separate groups pinned to the same eight logical processors took 14.377 and 95.908 s. Serial requests took 0.490–0.526 s. Both runs preserved the token IDs. This is a remedy for severe scheduling contention. The two pairs are too few to estimate an ordinary single-request gain. Reproduce it with `scripts/bench_shared.py qwen4 --inputs 8 12 --steps 3 --rounds 2 --out local-runs/overlap.json`.

The [cache measurements](results/desktop/cache.md) illustrate the effect. A Qwen4 Q4_K gate projection with 2,048 inputs uses 1,152 bytes per output neuron. A 32-row strip occupies 36 KiB of weights. Eight 2,304-input Inkling rows occupy 10.125 KiB. Activations, scales and partial sums take additional space. The presets use the elapsed times of complete requests. The 32 MiB of L2 is split among eight P-cores and four E-core clusters. The shared L3 holds 36 MiB. A decode pass uses gigabytes of weights, so reuse across several inputs in one matrix operation matters more than retaining weights until the next token. The [operator profiler](scripts/report_profile.py) also simulates reuse between matrix calls. [Research on hybrid CPU scheduling](https://arxiv.org/abs/2411.19542) and [separate prompt and decode optimization](https://arxiv.org/abs/2507.18454) informed the worker experiments. All thresholds here come from this machine.

**Use local SSD space for fast starts.** Preparing a model converts selected tensors to the runtime's interleaved row layout once, without requantization. Retain the original GGUFs. The optional files live in `models\.llmcpu\`, separate from all model downloads. Preparation hashes the sources and packs, then publishes the completed directory. Quick launches check file identity, length and modification time. Use `--verify` for a full content check. A changed source selects a different cache directory. Remove an unwanted pack only when its model is closed.

| `--weights` | Behavior |
|---|---|
| `auto` | Use `repack` without a prepared pack. With one, use `stream` for the pinned Granite MoE package on Linux and `adaptive` elsewhere. |
| `adaptive` | Probe a few mapped bytes. On a warm dense Qwen3.8 pack with enough RAM, use one background worker to touch pages during startup. For slow pages, request selected Qwen4 experts together or preload a smaller bank if memory permits. |
| `stream` | Use the prepared pack and request selected expert projections, including row-major GGUF tensors. |
| `pipeline` | Use a prepared pack and a background worker for bounded expert hints. Keep ordinary GGUF hints synchronous. Experimental. |
| `stream-gguf` | Read original GGUFs directly with selective expert hints and no additional pack. As with `mapped`, the compute layout can change. |
| `packed` | Map the prepared pack and rely on demand paging alone. |
| `preload` | Ask the OS to prefetch the complete prepared pack. |
| `repack` | Convert into memory on each launch. No additional model files needed. |
| `mapped` | Map original GGUFs with runtime repacking disabled. Kernel layout and rounding can change. |
| `resident` | Disable mmap and lazy tables. This can use substantially more RAM. |

**Keep the layout fixed for reproducible output.** In a [three-model comparison](results/desktop/weight-layouts.md), each layout matched unmodified llama.cpp for all 456 score vectors. Switching layouts changed the code completion on all three models. With the longer 256-token prompt the completions matched, and mapping Qwen2.5 1.5B Q4_0 finished 1.43× faster with a final resident set 825 MiB smaller. Use `scripts/bench_weight_layouts.py` to check both layouts on Linux with AVX-512 VNNI.

Read-ahead is advisory. The OS manages page eviction and may read surrounding pages. It does not guarantee a fixed RAM ceiling or disk traffic count. The demand read runs **after** expert selection. It never changes the expert IDs or skips any computation. The packed hook can request multiple projections for a layer together. The row-major hook groups adjacent selected experts into contiguous runs. The design draws on [LLM in a Flash](https://arxiv.org/abs/2312.11514) and [ExactMoE](https://arxiv.org/abs/2608.15383). The code uses [PrefetchVirtualMemory](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-prefetchvirtualmemory) on Windows and the runtime's `madvise` helper on Linux.

**Try selective read-ahead.** On Linux, `stream` requests up to 128 MiB of dense tensors per mixed pack during setup. The model's actual routing determines which expert projections to request. Set `LLMCPU_PACK_DENSE=0` to reproduce the previous selective reader. In [Granite MoE tests](results/desktop/read-ahead.md), dense-first streaming shortened the wait for the first token across three prompts. Warm responses had mixed results.

```sh
python3 scripts/fetch_desktop.py granite-moe
python3 scripts/prepare_weights.py granite-moe
python3 scripts/local.py granite-moe "Explain what an expert is in an MoE." --weights stream --steps 96
```

**Test prediction separately.** [STBLarge §4.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) inspired a [CPU scheduler](src/desktop/expert_reads.hpp) for optional expert hints. With `--weights pipeline`, set `LLMCPU_LOOKAHEAD` before launch. The default `0` submits demand hints on a worker. Values `1` through `3` submit selected pieces before the compute barrier and leave predictions to the worker. The choices are repeated routing history (`1`), a low-precision copy of the next gate (`2`), or the highest-ranked previously unseen expert among its likely choices (`3`). The gate predictor requires adjacent layers in the same pack, compatible FP32 gates and an eligible single-token input. It can use up to 128 MiB of extra gate codes. AVX-512 VNNI accelerates prediction when available.

The worker visits pieces of at most 256 KiB and can hint up to 512 KiB for one predicted expert before the next routing replaces pending work. Linux skips resident ranges. Hints already submitted may still complete. Use `python3 scripts/bench_reads.py granite-moe --out local-runs/reads.json` to compare. See the [read-ahead report](results/desktop/read-ahead.md) for the Linux cold-pack test and its limitations.

### Reading experts on demand

For a cold start with GPT-OSS 20B on Linux, use `--tuned-ops`. It selects `--weights stream-gguf` when the weight choice is automatic. It requests the gate, up and down projections together as soon as a layer selects its experts. It needs no prepared pack. For a manual comparison, these two commands use the same loading policy.

```sh
python3 scripts/local.py gpt-oss-20b "What is a CPU cache?" --tuned-ops --threads 3 --ctx 2048 --steps 128
LLMCPU_RAW_DEMAND=1 python3 scripts/local.py gpt-oss-20b "What is a CPU cache?" --weights stream-gguf --threads 3 --ctx 2048 --steps 128
```

The [preset check](results/desktop/read-ahead/launcher/summary.md) compares the generated token IDs and the routing trace from the two commands. The status on standard error reports coverage. Already resident pages need no read. The [earlier cold comparison](results/desktop/read-ahead.md#reading-gpt-oss-without-a-pack) measured 1.40× to 1.54× faster launch-to-completion times than plain mapping for three eight-token requests. For warm repeats, test `--weights mapped` without `--tuned-ops`. For per-projection hints use `--weights stream-gguf` alone.

The preset rejects different weight modes and conflicting operator settings. It leaves the next-layer predictor and priority metadata loading off. These [STBLarge experiments](results/desktop/read-ahead/rotation/README.md) measured the extra speed and I/O costs of predictions separately. [Sharing read requests across workers](results/desktop/read-ahead/team/serve/summary.md) also stayed experimental. It lost five of eight cold launches on the two prompts that used helpers, and the control with no helper activity also varied widely.

On Linux with at least two workers, the optional [next-layer predictor](results/desktop/read-ahead.md#loading-router-data-earlier) can use this wait to estimate which expert pages to read next. Add `LLMCPU_RAW_META=1 LLMCPU_RAW_NEXT=issue` before `python3` in the command above. Leave out `LLMCPU_RAW_NEXT` to prioritize only the small router inputs. The model always computes its own routing. In 12 cold comparisons, 97.2% of predicted windows were needed. Launch through completion improved by a median factor of 1.037× over ordinary layer reads, with losses on four requests. Both options are off by default.

**Reuse a document.** `--context-file` inserts a local UTF-8 reference once at the beginning of the conversation. Interactive chat reuses the session's prompt state in RAM. To reuse a document across independent launches, add `--cache-document` on each call.

```powershell
.\llmcpu.ps1 qwen4 "Which teams own the migration?" --context-file .\notes.txt --cache-document
.\llmcpu.ps1 qwen4 "Which dates are still open?" --context-file .\notes.txt --cache-document
```

The first call evaluates and saves only the common token prefix before the question. Later runs verify and restore its model state. The cache key covers the model, runtime, settings and tokenized prefix. The server checks the actual common prefix before reusing it. New questions and answers are computed normally. The first call pays preparation and hashing costs. A checkpoint can take hundreds of MiB. **The state includes recoverable document tokens and is unencrypted.** Store sensitive documents accordingly. Close the model before removing checkpoints from `models\.llmcpu-context\`.

**Check the answer after splitting a prompt.** In a [Qwen3 0.6B test](results/desktop/document-alignment/README.md), saving all 355 common tokens changed the first generated token. A 256-token checkpoint reproduced all 467 IDs and 70,954,112 vocabulary scores per mode. The model still extracted only one of four columns correctly on 24 rows and three of four on 12 rows. Validate the returned values against the source. The best place to split a prompt can depend on the model and the question.

For independent edits to the **same original document**, Qwen4 on the bundled CPU runtime or the matching b13171 CUDA plugin can combine a checkpoint with `--draft extrapolate`. Keep the file and settings unchanged between requests. Each request verifies new proposals against Qwen4. The saved state ends before the instruction, so the second command starts from the original report. A change to the backend, document, proposal limit or replay settings requires a new checkpoint. The [matched CPU and CUDA runs](results/desktop/document-edit.md#what-if-the-gpu-makes-the-same-guesses) use the same proposals on both devices.

```powershell
.\llmcpu.ps1 qwen4 'Change `revision A` to `revision B`. Return the complete report.' --context-file .\report.txt --cache-document --tuned-ops --draft extrapolate --draft-tokens 511 --steps 1024
.\llmcpu.ps1 qwen4 'Change `revision A` to `revision C`. Return the complete report.' --context-file .\report.txt --cache-document --tuned-ops --draft extrapolate --draft-tokens 511 --steps 1024
```

Only the final document state is needed for this mode, so the server skips intermediate rollback snapshots. The live slot still caches the conversation. A long proposal can introduce a pause between bursts of text. Use a smaller `--draft-tokens` limit if smooth streaming matters more. Other draft modes and custom servers cannot use disk checkpoints.

**Try suffix proposals for repeated passages and code edits.** The AVX2 reverse search finds a prior suffix in the current request. A longer match increases the proposal length. The target model verifies the candidates in a batch. This is a small, local implementation inspired by [SuffixDecoding](https://arxiv.org/abs/2411.04975) and [speculative decoding](https://arxiv.org/abs/2211.17192). Acceptance and wall time depend on the prompt. Batched verification can change floating-point rounding and the generated IDs. The default is direct greedy decoding.

For systematic code edits, `--draft edit` can resume from an earlier match after a changed token. An edit can replace a short span with a different number of tokens. The predictor requires two matching examples and checks for conflicting uses before it applies the change. For numbered records it looks for three consecutive blocks whose ordinary tokens match and whose numbers are fixed or advance by a consistent step. Across an instruction boundary, the new output must confirm the progression before proposals resume. The predictor queries the model's tokenizer for decimal IDs, including for models that split digits. These rules use only the current request and committed output. A bounded rollback window lets supported recurrent models rewind a rejected edit. The target checks every proposed token. [CopySpec](https://arxiv.org/abs/2502.08923), [FastCoder](https://arxiv.org/abs/2502.17139) and [an empirical study of speculative decoding for code](https://arxiv.org/abs/2604.26469) motivated separate tests for rewriting, copying and free-form generation.

```powershell
.\llmcpu.ps1 qwen4 "Rename total to subtotal throughout the code." --context-file .\example.py --draft edit --steps 1024
.\llmcpu.ps1 qwen4 "Rewrite the document, fixing punctuation only." --context-file .\notes.txt --draft suffix --steps 1024
& $py scripts\fetch_desktop.py qwen4-mtp inkling2-dspark
.\llmcpu.ps1 qwen4 "Explain a merge join." --draft mtp
.\llmcpu.ps1 inkling2 "Explain a merge join." --draft dspark
```

Use `--draft extrapolate` for a table or program with repeating rows and changing numbers. It checks four recent rows for constant first or second differences. If the request gives an explicit range and four matching example lines, it can also propose the continuation up to that endpoint. `LLMCPU_SEQUENCE_RANGE=0` disables the request-based guess. The target verifies up to 127 proposals per pass by default. The [finite difference method](results/desktop/matrix-methods.md#continuing-a-numerical-sequence) can guess the wrong stopping point. It falls back to the edit drafter when there is no usable pattern. For a full-answer test, run `scripts\bench_rewrite.py qwen4 --sequences --engines cpu cpu-edit cpu-extrapolate cuda --trials 3`. The checker grades every row, includes a requested exception and compares the hash of every delivered CPU token with direct generation.

`--draft-min` sets the minimum suffix match to six tokens by default. `--draft-tokens` sets the proposal limit, with a default of 31 for suffix or edit (up to 511), three for Qwen MTP, and four for Inkling DSpark. Qwen can propose up to 15 tokens. Inkling can propose up to seven. The default recurrent replay window covers up to 31 draft tokens. Qwen3.8 has a built-in prediction head. A separate MTP or DSpark file has its own weights. The loader checks the target file identity before using the prepared pack. `--draft-p-min` sets a minimum proposal confidence between zero and one for the neural heads. Their extra computation can slow down a single CPU request. Use [fixed-length proposal tests](scripts/bench_desktop.py) and [checked rewrites](scripts/bench_rewrite.py) to include the cost of rejected guesses.

**Verify longer passages.** For copying or sparse edits, try `--draft edit --draft-tokens 127`. The largest supported verification group contains one anchor and 511 proposals. The [two-page comparison](results/desktop/verification-512.md) checks the complete vocabulary at every position on all three models. A short match starts with a smaller proposal. Wrong guesses require additional work. The [worker measurements](results/desktop/verification-pools.md) and [long verification tests](results/desktop/verification-long.md) compare every target score with a sequential reference at a fixed history. Those times omit prompt processing, drafting, rejected guesses and delivery to the client. Use the rewrite benchmark to measure time to a complete answer. Its `--wide` workload checks the full delivered CPU token stream on a survey edit and an 80-line CSV continuation. It records the largest batch the target evaluated, including batches that rejected proposals.

```powershell
# Alternate two warm Qwen4 servers, without prompt reuse.
python scripts\bench_ranges.py --rounds 4 --out local-runs/ranges-direct.json
python scripts\bench_ranges.py --rounds 2 --cuda-mtp --out local-runs/ranges-mtp.json
python scripts\bench_ranges.py --rounds 4 --cuda-sequence --out local-runs/ranges-same.json
python scripts\bench_ranges.py --cases functions sections catalog revision --rounds 4 --out local-runs/records-direct.json
python scripts\bench_ranges.py --cases functions sections catalog revision --rounds 2 --cuda-mtp --out local-runs/records-mtp.json
python scripts\bench_rewrite.py qwen4 --wide --steps 1536 --engines cpu cpu-splice-255 cpu-splice-511 cpu-extrapolate-511 cuda --out local-runs/wide
```

**Predict a table conversion or repeated code.** Use `--draft splice` or `--draft extrapolate` with a blank line between the instruction and at least four input rows. Lists, simple delimited fields and identifiers in flat declarations can supply the changing parts. The [row predictor](src/desktop/row_forecast.hpp) can try up to 15 tokens after the first observed transition. It learns punctuation and indentation for longer guesses only after seeing two matching transitions in the output. A longer forecast starts with up to 31 guesses. If verification confirms the next part, the planner can use the full draft limit. It can rejoin a field split across different token boundaries only when the bytes agree. Every ID already committed by the model stays in place. For [the earlier behavior](results/desktop/row-forecast.md#making-the-first-prediction-earlier), use `LLMCPU_ROW_PROBE=0` to skip the first short row guess and `LLMCPU_COPY_REJOIN=0` to disable local recovery after a copy mismatch. `LLMCPU_SOURCE=0` disables both row and literal-copy prediction. See the [paired latency, full token checks and lookup controller experiment](results/desktop/row-forecast.md).

**Compare the same forecast on both processors.** The default and `--cuda-mtp` use the separate release server. With `--cuda-sequence`, both processes use the same planner and proposal cap. The second process loads `.deps\cuda-b13171\ggml-cuda.dll` and requests CUDA0 explicitly. The report checks full layer offload, actual verification widths, delivered token hashes, identical text, and correctness separately. This needs the matching Windows release libraries. The same option is available for a single local request as `--backend cuda --draft extrapolate`. The default inference path stays on the CPU.

**Propose a repeated change from the instruction.** `--draft splice` recognizes a small set of simple rename and replacement requests. The tokenizer checks the proposed source and replacement spans. Alignment with the input controls how long a span to propose. It falls back to the edit predictor if the instruction is ambiguous. Like any draft it can be wrong, and only target-verified tokens reach the output. It defaults to 127 proposals. With `--draft edit` or `--draft splice` the default replay window is 31. On Qwen4 or Qwen3.8, `LLMCPU_EDIT_REPLAY` can request up to 255. Inkling retains the 31-position cap. Each request can still propose more tokens than it can replay.

```powershell
.\llmcpu.ps1 qwen4 "Rename total to subtotal throughout the code." --context-file .\example.py --draft splice --steps 1024
```

On this machine Qwen4 uses the larger worker pool starting at a verification width of 96, counting the anchor. Inkling uses it at eight and Qwen3.8 at four. The attention reducer retains the original number of partial sums. [Private KV views](results/desktop/verification-private.md) restrict each token to the same cache extent as a single decode, even when a batch crosses a page boundary. The [longer checks](results/desktop/verification-private-long.md) reach 256 inputs. Flags `LLMCPU_VERIFY_BATCH` and `LLMCPU_PRIVATE_KV` override these choices.

**Vote on shorter repeated passages.** The experimental `--draft consensus` starts with the same edit and series logic. If it finds fewer than five suggestions, it also examines shorter matches, down to two IDs for repeated occurrences or three for a single example. The short search can go below `--draft-min`. At each position at least three quarters of the original longest matches must agree on the entire proposed continuation so far. A disagreement can end the block early.

**Combine editing with a neural draft.** `--draft hybrid` tries a long match in the session first. If the match is too short it switches to the model’s prediction head. This requires the same files as `--draft mtp` or `--draft dspark`. The client never asks an online model for proposals. The Qwen heads can also update their key and value caches without computing discarded logits when they catch up on verified tokens.

Use `--draft hybrid --draft-span 511 --draft-recent` when a request may switch between original writing and long predictable passages. The CPU can copy text, apply an edit or extrapolate numeric columns for up to 511 positions. When that fails, the prediction head gets just three Qwen guesses or four Inkling guesses. `--draft-tokens` changes that shorter limit. Without `--draft-span`, hybrid keeps its original 31-token lookup window. In either mode, the target model checks the proposals. Large batches can increase pauses between groups of tokens. To compare both settings on ordinary generation, copying, editing and code, run `scripts\bench_desktop.py qwen4 --engines cpu cpu-auto cpu-hybrid cpu-hybrid-span cpu-hybrid-span-recent cuda --inputs 32 --outputs 64 --code --copy --edit --series`.

The experimental `--draft hybrid --draft-extend` searches again after the neural draft. The suffix must include the entire draft and at least two committed tokens. This can add up to eight IDs from the current request without another prediction-head call. The target checks the combined block in order. [How the vote works](results/desktop/matrix-methods.md#extending-a-draft-with-repeated-text).

`--draft-joint 0.3` multiplies successive confidence estimates from the top ten draft scores. Falling below the threshold stops extension of the proposal. For DSpark the entire block already exists, so truncation saves only verification work. `--draft-adaptive` samples the time for two direct steps and compares the cost of each neural draft and verification with the time for the same number of direct steps. Repeated losses cause progressively longer pauses. The controller resets on each request. These options affect proposals only. [SPIRIT](https://arxiv.org/abs/2612.08211) also uses runtime feedback, in its case for choosing layers to skip. [SubTernary](https://arxiv.org/abs/2610.28671) explores how to reduce CPU switching and rollback overhead.

**Pause expensive guesses.** Add `--draft-margin` to a CPU neural run using `--draft-recent`. The first two direct steps measure the local decode cost. When guesses cost too much time, the server pauses drafting for up to 8, 16, 32 or 64 steps. Three successive large gaps between the top two observed scores can restart it early. A vocabulary screen may hide the runner-up, so this gap only affects scheduling. The target still verifies each proposed token. In [the Inkling test](results/desktop/latency-margin-inkling2.md), the packed, screened block method improved from 5.896 to 5.376 seconds at 256 → 64, but slowed from 3.479 to 3.619 seconds for code. Keep this setting optional.

**Try the first Inkling block immediately.** Use `--draft-odds` with `--draft-block` to pause later guesses when their measured cost and verified prefix show a loss. For hybrid requests, `--draft-lookup-min 16` separately requires a plain text match to offer at least 16 positions before it takes precedence over a neural guess. This setting measures the available continuation after applying the match-length limit. It leaves explicit edits and numerical predictions alone. Both settings are experimental. See [how losses are counted](results/desktop/matrix-methods.md#pausing-a-block-predictor).

**Check Inkling's greedy transitions.** For a bundled CPU `--draft dspark` or Inkling `--draft hybrid` request, `$env:LLMCPU_DSPARK_CHAIN = "1"` skips the distribution and draw buffers needed for probabilistic sampling. AVX2 finds the last maximum after the original logit cap. The `check` setting compares that ID to the original graph at every intermediate position. Set the variable to `"0"` to restore the baseline. `scripts\bench_spark.py` compares all three settings on both the full draft vocabulary and the recent candidate list, with TTFT and maximum token gaps. None of these settings bypasses target verification.

**Choose the draft length by elapsed time.** `--draft-budget` defaults to a cap of seven guesses with `--draft mtp`, `--draft dspark` or `--draft hybrid`. It estimates progress per unit of time from the current request's costs and accepted prefixes. Use `--draft-tokens` to lower that cap or raise it to 15 on Qwen. A longer window works best when the next tokens are very predictable. Each extra MTP step takes time even when the target rejects it. This replaces `--draft-joint`. The [three-model benchmark](results/desktop/latency-budget.md) compares ordinary generation, copying and code. The [cost model](results/desktop/matrix-methods.md#when-to-stop-proposing-tokens) can stop before an expensive verification step even with high proposal confidence.

**Reconsider Qwen guesses before verification.** Try `--draft mtp --draft-recent --draft-trim` with Qwen4 or Qwen3.8. This enables the time budget. When the head finishes a draft the CPU compares all shorter prefixes, charging every option the same time already spent drafting. It can discard the whole draft and generate one regular token. Use `--draft-tokens 15` to try longer runs. The [decision rule](results/desktop/matrix-methods.md#choosing-how-much-of-a-qwen-draft-to-verify) also works with the neural part of `--draft hybrid`.

**Score a whole Inkling block.** `--draft-block` enables the time budget and evaluates the prefix lengths of the available DSpark block using all its scores. It may decide to verify just the anchor. Use it with `--draft dspark` or the Inkling `--draft hybrid` mode. Combine it with `--draft-adaptive` to skip future predictions if they stop paying for themselves. See the [policy and test](results/desktop/matrix-methods.md#choosing-after-a-complete-block).

**Use the previous target scores for proposals.** `--draft-recent` works with `--draft mtp`, `--draft dspark` or `--draft hybrid`. It uses a small rolling set of likely vocabulary rows, prompt IDs and a reserved common prefix. The candidate set is cleared for each request. No prediction index needs to be prepared. This replaces `--draft-rank`. It can change proposed IDs or make a draft less effective. The target can still choose from the entire vocabulary. See [how the selector works](results/desktop/matrix-methods.md#using-recent-target-scores-to-propose-tokens). On Inkling 2 it scores the same short list in the shared output matrix and the DSpark Markov correction. The [two-matrix check](results/desktop/projection-spark.md) compares both against the original scores. To check both against full scores, run `scripts\bench_projection.py inkling2 --ranks -2 --check --draft-tokens 4 --inputs 32 copy code zh --outputs 64`. Use `--ranks 0 -2` without `--check` for timing.

**Use eight rows per dot product in the Qwen4 draft.** Set `$env:LLMCPU_Q40 = "1"` for the bundled CPU runtime. The [signed-nibble kernel](results/desktop/matrix-methods.md#one-correction-for-eight-draft-rows) works with both the full and the recent draft vocabulary. Set it to `"0"` to compare with the original. Run `build\desktop\bin\check-kquants.exe --q40` for the guarded kernel comparisons. Use `scripts\bench_projection.py qwen4 --q40 --ranks -2 256 --check --inputs 32 copy code zh ja edit --outputs 64` to compare selected rows with the original full projection. The rank-256 test uses the prepared draft projection.

```powershell
.\llmcpu.ps1 qwen4 "Explain a merge join." --draft mtp --draft-recent --draft-keep 4096
```

**Experiment with smaller matrix reads.** Preparing the two optional search formats requires Python packages `numpy` and `gguf`. This machine used `& $py -m pip install numpy==2.5.5 gguf==0.19.0` during online setup. The generation path uses local mapped files and assembly. Preparation reads only the local GGUF weights. It needs no prompts, training data or GPU. File names and metadata identify the source. Run either preparation command again with `--verify` for checksum verification.

```powershell
& $py scripts\prepare_projection.py qwen4 qwen38 --rank 256
.\llmcpu.ps1 qwen4 "Write a merge function." --draft hybrid --draft-rank 256 --draft-tokens 5 --draft-joint 0.3
& $py scripts\prepare_screen.py qwen4 inkling2 qwen38
.\llmcpu.ps1 qwen4 "Explain a merge join." --screen-vocab
& $py scripts\prepare_screen.py qwen4 inkling2 --bits 3 --dual-bound
& $py scripts\prepare_screen.py qwen4 inkling2 --bits 3 --dual-bound --verify
.\llmcpu.ps1 qwen4 "Explain a merge join." --screen-vocab-3
```

- `--draft-rank` projects the Qwen **draft** output matrix onto its top centered principal directions. The assembly searches signed byte coefficients and refines candidates with the original draft weights. `--draft-keep` reserves common IDs, and `--draft-candidates` budgets additional rows. The target still scores its entire vocabulary. [SlimSpec](https://arxiv.org/abs/2605.10453) and [SpecVocab](https://arxiv.org/abs/2602.13836) motivated the comparison with a static shortlist. The [draft search benchmark](scripts/bench_projection.py) measures recall and latency.
- `--screen-vocab` is a separate experiment for **direct greedy** CPU decoding. A four-bit estimate and an error bound per row identify candidates for exact rescoring. The residual bound uses the actual stored scales and the same quantized activation as the full matrix. [CSV-Decode](https://arxiv.org/abs/2511.21702) also bounds possible scores, using clusters. Here each vocabulary row has its own radius. The screened vector omits losing logits and cannot be used for probability estimates. The four-bit option excludes all drafts, external servers, thinking mode and JSON schemas. The sampler checks for penalties, grammars, biases and probability requests and falls back to the full matrix when required. See the [same-input checks](results/desktop/screen.md) and [latency benchmark](scripts/bench_desktop.py).

- `--screen-vocab-3` uses a three-bit estimate under the same greedy-only restrictions. When a `--dual-bound` file is present it takes precedence over the ordinary three-bit file. Each row includes an extra four bytes. The runtime can choose the tighter of two independent error bounds without knowing which token will win. The [arithmetic and its limits](results/desktop/reversible.md) explain why preserving the winning token and preserving a complete score vector are different tests.

- `--screen-vocab-subspace` adds a third error bound based on eight directions learned from a fixed calibration passage. Its preparation needs the bundled CPU checker and the local GGUF. It never reads previous chats. Its [derivation](results/desktop/reversible.md#a-tighter-bound-for-correlated-activations) uses the current activation, even if it is unlike the calibration data. This still requires greedy decoding.

```powershell
& $py scripts\prepare_screen.py qwen4 inkling2 --bits 3 --subspace-bound
& $py scripts\prepare_screen.py qwen4 inkling2 --bits 3 --subspace-bound --verify
.\llmcpu.ps1 qwen4 "Explain a merge join." --screen-vocab-subspace
```

**Balance the remaining exact work.** The [balance checks](results/desktop/screen-balanced.md) cover independent requests and speculative edits. In the [latency comparison](results/desktop/layouts-balanced.md), the fitted search alone had a lower median end time on both 512-token prompts. Add `--screen-balance` to a calibrated subspace, fit, mixed or sign search. A short AVX2 pass lists the survivors in ascending order. The next pass divides those rows evenly across workers. Each verification column has its own list. Compare this additional pass with `scripts/bench_layouts.py qwen4 inkling2 --vocabulary fit --rounds 6`.

**Share parity bits in the two-bit search.** An experimental `--screen-vocab-lattice` uses the rank-one correction and gives each octet a choice between two grids. Negating both factors of a product makes it possible to store the grid choices in the scale without extra weight bytes. The original rows remain available for rescoring. See the [equations and bounds](results/desktop/matrix-methods.md#sharing-a-parity-bit-among-eight-weights).

```powershell
& $py scripts\prepare_screen.py qwen4 inkling2 --bits 2 --fit-bound --lattice --sign
& $py scripts\check_screen.py qwen4 inkling2 --bits 2 --fit --lattice --sign --out local-runs\check-grid
.\llmcpu.ps1 qwen4 "Explain a merge join." --screen-vocab-lattice-sign
```

**Prefetch Qwen4 vocabulary rows.** With a calibrated screen, use `--screen-prefetch` in place of `--screen-balance`. This keeps the balanced assignment and prepares one integer correction per activation. The Q8_0 assembly reads ahead by two entries in the list of surviving rows. Test and time this separately after preparing the fitted file.

```powershell
& $py scripts\check_screen.py qwen4 --bits 3 --fit --prefetch --out local-runs\check-read-ahead
& $py scripts\bench_layouts.py qwen4 --vocabulary fit --prefetch --inputs 32 512 --outputs 32 128 --rounds 8 --out local-runs\time-read-ahead
```

**Fit tighter bounds offline.** `--screen-vocab-fit` keeps the same three-bit codes and uses a different scale optimizer. `--screen-vocab-sign` adds a second pass that reads the residual signs only for uncertain rows. If the second test is also inconclusive, the original dot product decides. Preparation uses a fixed calibration passage and the actual stored GGUF. Run the preparation command with `--verify` to check file hashes.

```powershell
& $py scripts\prepare_screen.py qwen4 inkling2 --bits 3 --fit-bound --sign
.\llmcpu.ps1 qwen4 "Explain a merge join." --exact-pack --screen-vocab-fit
.\llmcpu.ps1 qwen4 "Explain a merge join." --exact-pack --screen-vocab-sign
```

**Use a two-bit estimate with a variable offset.** Each group of 32 weights needs ten bytes. Its scale holds four bits that shift the grid of four levels. Error bounds use the values read back from the finished file. As with the other screens, the full weight matrix stays available. This can reduce reads during greedy generation. It increases the space needed on disk.

```powershell
& $py scripts\prepare_screen.py inkling2 qwen4 --bits 2 --fit-bound --sign
& $py scripts\check_screen.py inkling2 qwen4 --bits 2 --fit --sign
.\llmcpu.ps1 inkling2 "Describe a wind turbine." --exact-pack --screen-vocab-affine
.\llmcpu.ps1 qwen4 "Describe a wind turbine." --exact-pack --screen-vocab-affine-sign
```

**Remove a shared direction first.** This variant fits the two-bit grid after separating one common vector, then adds each row's share back at run time. It takes two extra bytes per row and one vector per vocabulary. As with other partial searches, use it for greedy generation only. The [math and error allowance](results/desktop/matrix-methods.md#separating-one-shared-direction-from-the-small-matrix) cover the correction.

```powershell
& $py scripts\prepare_screen.py qwen4 inkling2 --bits 2 --fit-bound --shared-axis --sign
& $py scripts\check_screen.py qwen4 inkling2 --bits 2 --fit --shared-axis --sign
.\llmcpu.ps1 qwen4 "Explain telescoping sums." --exact-pack --screen-vocab-axis-sign
```

A more compact variant budgets three bits for eight positions in a block and two bits for the other 24. Prepare with `--mixed-bound` in place of `--fit-bound`. The flags are `--screen-vocab-mixed` and `--screen-vocab-sign-mixed`. In the [first mixed experiment](results/desktop/screen-mixed.md), the smaller estimate required more exact rows than the uniform three-bit version. See the [latency comparison](results/desktop/latency-mixed.md) and [error bounds](results/desktop/matrix-methods.md#a-smaller-matrix-that-can-rule-out-losing-tokens).

The uniform three-bit layouts can also screen target scores for `--draft suffix`, `--draft edit` or `--draft splice`. A pair of verification positions can share each unpack. Add `--screen-quad` to share the unpack across four positions when available. The remaining columns use pairs or single dots. Each position has its own input, score threshold and fallback. `LLMCPU_SCREEN_BATCH` controls the maximum eligible group width including the anchor. It defaults to eight, permits 1–512 and leaves longer groups on full scoring. The client requires stable verification for this combination.

With `--screen-quad`, groups above 32 positions reuse a strip of up to 256 KiB across 16 columns. A 512-position Qwen4 screen uses about 485 MiB per full score or index matrix. The balanced path holds estimates, integer survivor lists and output scores. The checker also computes the dense reference. The [long edit checks](results/desktop/screen-cache.md) cover both Qwen4 and Inkling 2. To reproduce the Qwen4 check, use `scripts\check_screen.py qwen4 --bits 3 --fit --quad --balance --splice --draft-tokens 511 --inputs passage --outputs 591`. To measure the complete answers, add `cpu-splice-quad-255` or `cpu-extrapolate-quad-511` to the `--wide` rewrite benchmark. Both require the fitted vocabulary file.

Neural proposals can also use a uniform three-bit screen. `--draft-scan` scans the target's scores with AVX2 for eligible greedy requests. The client enables it automatically with a screen. Add `--draft-recent` to propose from the target rows the screen kept, plus the usual fixed and context IDs. A row absent from this list can still win any target step. The short list can change proposal confidence and the number of rejections. The `--recent` check runs a separate direct target, then checks every bound and compares the shadow and timed proposal counts. Use these commands after preparing the fitted three-bit file and the neural head.

```powershell
.\llmcpu.ps1 qwen4 "Write a short merge function." --draft mtp --draft-tokens 3 --screen-vocab-fit
.\llmcpu.ps1 inkling2 "Write a short merge function." --draft dspark --draft-tokens 4 --draft-recent --screen-vocab-fit --screen-quad
& $py scripts\check_screen.py qwen4 --bits 3 --fit --quad --neural --recent --draft-tokens 3 --inputs 32 copy code zh --outputs 48
& $py scripts\check_screen.py inkling2 --bits 3 --fit --quad --neural --recent --draft-tokens 4 --inputs 32 copy code zh --outputs 48
& $py scripts\check_screen.py qwen4 --bits 3 --fit --neural --draft-tokens 3 --inputs copy code 32 --outputs 64
& $py scripts\check_screen.py inkling2 --bits 3 --fit --neural --draft-tokens 4 --inputs copy code 32 --outputs 64
```

**Reuse exact integer products across prompt tokens.** On the measured i9-13900K, Qwen3.8 automatically folds Q6_K group scales into the weights once per tile in CPU memory. This requires no extra files. Set `$env:LLMCPU_FOLD6 = "0"` to disable the preset. In [six paired rounds](results/desktop/layouts-fold6.md), the median time to the first token on a 512-token prompt with 16 output tokens fell from 9.50 to 8.36 seconds. The [same-input comparison](results/desktop/lossless-fold6.md) found identical bits in all 47,677,440 scores tested.

Qwen3.8 also uses a queue of two-dimensional Q4_K tiles. Each worker finishes the entire sum for its rows and tokens. The default tile is up to 64 rows by 96 input tokens. The final jobs are smaller to balance completion across the two core types. Set `$env:LLMCPU_Q4_TILES = "0"` to restore the earlier schedule. The [paired measurements](results/desktop/layouts-tile4.md) isolate this setting with Q6_K folding enabled in both arms. See [matrix timings](results/desktop/tiles.md) and [full score checks](results/desktop/lossless-tile4.md).

**Read fewer weight bytes with exactly reversible layouts.** `--lossless-floats` checks wide router and control matrices at load time. The CPU can omit the low 16 bits only when every one of those bits is zero. This adds a small in-memory copy. It requires no conversion step. Inkling's optional `--palette-experts` maps additional lookup files from disk. Preparing those files uses the same `numpy` and `gguf` packages as the search formats.

```powershell
.\llmcpu.ps1 qwen4 "Explain a merge join." --lossless-floats
& $py scripts\prepare_palette.py inkling2
& $py scripts\prepare_palette.py inkling2 --verify
.\llmcpu.ps1 inkling2 "Explain a merge join." --lossless-floats --palette-experts
```

Keep the original GGUF. Ordinary table layouts still use it during prompt processing. The joint formats can also handle prompt batches. Unsuitable matrices always use the original representation. On the tested Inkling weights, 10 of 12 Q8_0 expert down projections fit the tables. Their representation shrinks from 3.61 GB to 2.13 GB including lookup tables and headers. The extra files occupy 1.98 GiB on the SSD. They cover only those matrices. The code never attempts to recover precision already discarded before the GGUF was published. See [how the packing works](results/desktop/reversible.md), the [full-score comparison](results/desktop/lossless-checks.md) and [paired timing trials](results/desktop/layouts.md).

Inkling can also store Q5_0 expert codes in small tables. Use `--palette-experts q5` for Q5_0 alone or `--palette-experts both` to use both sets of tables. Qwen4 can store the high byte of BF16 weights as a reversible table index, or rearrange Q8_0 matrices in eight-row tiles for the CPU. The latter keeps exactly the same number of bytes per weight. Choose `--dense-layout bf16`, `--dense-layout q8` or `--dense-layout both`. Each layout is optional. Preparing just one Qwen4 layout uses `--layouts bf16` or `--layouts q8`.

```powershell
& $py scripts\prepare_palette.py inkling2 --q5
& $py scripts\prepare_palette.py inkling2 --q5 --verify
.\llmcpu.ps1 inkling2 "Explain a merge join." --lossless-floats --palette-experts both
& $py scripts\prepare_dense.py qwen4
& $py scripts\prepare_dense.py qwen4 --verify
.\llmcpu.ps1 qwen4 "Explain a merge join." --dense-layout both
```

The optional `q8d` layout arranges neighboring rows and four-byte stripes so the CPU can reuse one activation broadcast for two dots. The number of stored bits stays the same. The two layouts have different headers and can coexist. Use `bf16-q8d` to combine the diagonal tiles with BF16 tables.

```powershell
& $py scripts\prepare_dense.py qwen4 --layouts q8d
.\llmcpu.ps1 qwen4 "Explain a merge join." --dense-layout q8d
# Prepare ordinary q8 tiles too for the three-way comparison.
& $py scripts\prepare_dense.py qwen4 --layouts q8
& $py scripts\check_lossless.py qwen4 --panels stored --prefixes 9 31 248 509 --out local-runs\stored-check
& $py scripts\bench_layouts.py qwen4 --panels stored --inputs 32 256 1024 --outputs 8 64 --rounds 8 --out local-runs\stored-timing
```

During preparation each independent decoder reconstructs the source bytes and compares them with the GGUF before publishing a file. Repeating preparation verifies an existing file. During inference the assembly reads packed weights directly. The [additional full-score comparisons](results/desktop/lossless-extra.md) and [rotating timings](results/desktop/layouts-extra.md) cover these options separately.

For smaller Inkling tables, `--joint` assigns a single index to the combination of the scale and both shuffle tables. Each expert has its own dictionary. The two filesets occupy about 3.63 GiB together. You can prepare them directly from the GGUF, or the encoder can reuse the larger tables if present. The independent decoder checks the result against the GGUF in either case. Choose `--palette-experts joint-q8`, `--palette-experts joint-q5` or `--palette-experts joint` for both.

```powershell
& $py scripts\prepare_palette.py inkling2 --joint
& $py scripts\prepare_palette.py inkling2 --q5 --joint
.\llmcpu.ps1 inkling2 "Explain a merge join." --lossless-floats --palette-experts joint
```

With a joint dictionary on this i9, prompt processing can also share each table lookup across several tokens assigned to the same expert. Set `$env:LLMCPU_JOINT_BATCH = "0"` for the earlier decode-only behavior. The [joint batch experiment](results/desktop/layouts-routed.md) rotates the ordinary CPU, single-token Q8_0, batched Q8_0 and both batched formats. The [full-score test](results/desktop/lossless-routed.md) checks for numerical changes separately.

**Change prompt arithmetic only when the tradeoff is acceptable.** `--fast-prefill` groups four prompt tokens and eight output rows per tile. A local transpose moves each row into its own VNNI lane. The assembly computes one integer sum per 32-value block before applying its scales. It handles strided dense Q8 matrices and scattered Q8 and Q5 expert routes. Both models retain the same stored weights and router, but changed FP32 rounding can alter activations and later choices. This option is separate from vocabulary screening. See the [distribution checker](scripts/check_prompt.py) and [prompt latency benchmark](scripts/bench_desktop.py).

**Choose the answer format deliberately.** `--think` allows model reasoning. By default the client requests the lowest effort. [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini#limitations) can still reason internally at its minimum setting. Its middle layers run three times per token. `--answer-only` starts Inkling in a visible response block. It can omit reasoning or repeat output. `--schema PATH` passes a local JSON Schema to the sampler. A syntactically valid answer can still be wrong. The client rejects nonlocal schema references. `--ctx` controls the token context and `--steps` caps generated tokens, including any internal reasoning. The default limits are 4,096 and 512 respectively.

The `--ubatch-size` option sets the maximum prompt microbatch between 1 and 2,048 tokens. Larger blocks can reuse the same weights for more input tokens, at the cost of larger scratch buffers. Changing prompt chunking can affect rounding.

**Skip illegal grammar rows.** `--schema .\answer.json --grammar-rows` asks the bundled CPU runtime to apply the current grammar mask before the output matrix. This works with direct generation or schema proposals, without vocabulary screening. The selector verifies the exact allowed tokens, uses the original weights for those rows and falls back when the grammar or sampler is unsuitable. [Grammar validation](results/desktop/matrix-methods.md#a-mask-from-the-grammar) checks the mask separately from factual accuracy. Inkling also accepts `--answer-only` with a schema. The empty continuation supplies no JSON characters.

**Check the best scores first.** Add `--grammar-scan` to `--schema` on the bundled CPU runtime to test up to 287 leading scores with the original grammar. A unique legal maximum wins. Ambiguous or unsupported cases take the full path. This can run alone, with `--grammar-rows` or with `--draft schema`. See the [three-model scan results](results/desktop/grammar-scan.md). Compare the two direct modes and their combination with `scripts\bench_grammar.py qwen4 --grammar-scan --cases object readings order plain --rounds 4`. A separate check compares successful shortcuts against the normal sampler. All timed CPU paths must emit the same token IDs.

**Propose a JSON field name.** With `--schema .\answer.json --draft schema`, a private copy of the grammar follows a run of unambiguous printable characters. It uses up to 64 generated tokens from this answer to guess whitespace, including line breaks and indentation before a JSON key. `LLMCPU_SCHEMA_INDENT=0` restores the inline spacing guesses. The target evaluates up to 15 proposed tokens together by default and checks them individually. A disagreement ends the block. When several characters are legal, literal prediction stops. The small Qwen presets can also try source rows as described below. The default uses the full vocabulary. Add `--grammar-rows` to check which tokens are legal separately at every position. The combined mode falls back to full projection on a mismatched, split or replayed draft. Compare the modes with `scripts\bench_grammar.py qwen4 --schema-rows --cases object readings order plain --rounds 4`. The test hashes every delivered CPU token, including reasoning, and compares the result against direct generation.

**Convert a list to JSON.** On the bundled CPU runtime, `--draft schema` can learn the formatting of a list from the first items the target writes. It then proposes further items from separate lines in the request. A proposal must preserve every token already predicted by the grammar. Each target step can accept it or pick something else. The [example schema](tests/qwen/string-list.json) specifies only an array of strings.

```sh
python3 scripts/fetch_desktop.py qwen3-0.6b
python3 scripts/local.py qwen3-0.6b 'Return these names as a JSON array, one string per line.

Amina
Bruno
Clara
Daniel
Elena
Fatima
Gabriel
Hugo' --schema tests/qwen/string-list.json --draft schema --ctx 1024 --steps 96
```

The bundled loader checks the architecture, dimensions and output matrix for `qwen3-0.6b`, `qwen3-4b`, `qwen2.5-1.5b` and the [local Q4_K_M conversion](results/desktop/avx512.md#reproduce-on-linux) at `models/q15/q4_k_m.gguf`. These models also support `--grammar-rows` and `--grammar-scan`. Unsupported shortcuts fall back to the full operation. A mismatched model under a preset name fails the loader check. Set `LLMCPU_SCHEMA_SOURCE=0` for literal predictions alone. For an ordinary constrained request, pass just `--schema`.

[Five rounds on two small Qwen models](results/desktop/grammar-qwen.md) showed faster list conversion with these predictions. Open-ended values and short answers may have little to reuse.

### Convert JSON records

Use `--draft splice` with a JSON array after a blank line. Both models passed the 16-record CSV check. For Python, use Qwen3 4B and give it the first output line as an example. To try CSV on Linux, run the following commands.

~~~sh
d=results/desktop/row-forecast/json
prompt=$(python3 -BS "$d/records.py" question --case csv)
LLMCPU_Q4_GEMV4=1 python3 scripts/local.py qwen3-4b "$prompt" \
    --weights mapped --threads 3 --ctx 2048 --steps 256 --draft splice --draft-tokens 127
~~~

For Python, use this prompt with the same command. Change `original` to `new` for a second set of names and cities.

~~~sh
prompt=$(python3 -BS results/desktop/row-forecast/examples/examples.py question --case original)
LLMCPU_Q4_GEMV4=1 python3 scripts/local.py qwen3-4b "$prompt" \
    --weights mapped --threads 3 --ctx 2048 --steps 256 --draft splice --draft-tokens 127
~~~

The [planner](src/desktop/row_forecast.hpp) learns a line format from the first outputs and proposes later lines using the supplied values. The model checks the proposed tokens and discards the rest of a batch after a disagreement. Set `LLMCPU_JSON_ROWS=0` to return to the earlier planner.

Use 4 to 2,048 objects with the same one to eight fields in the same order. Each object needs distinct keys and distinct values. Both keys and values must be printable ASCII strings of 1 to 128 bytes without escapes or outer spaces. The source limit is 256 KiB and the prompt must fit in the context. The earlier row matcher handles unsupported inputs.

If a colon introduces a worked example, put one example line after it and leave a blank line before the array. A [failed launch check](results/desktop/row-forecast/boundary/README.md) found that the old list parser included that line in the data. The JSON planner now recognizes a single example that starts with a letter, number or underscore within the first 4 KiB. The ordinary list and document rules stay in place.

In the [first test](results/desktop/row-forecast/json/summary.md), both models omitted names from the Python answers even with direct decoding. The [follow-up](results/desktop/row-forecast/examples/summary.md) specified the line count and gave the first line. Qwen3 4B printed all 16 statements in order on both lists. Qwen2.5 added Markdown fences to both answers. On the first list it also paired Olivia with Sydney and left out Pedro. Check any generated code before using it.

The times are medians in seconds, including prompt evaluation on a running AVX-512 server with three workers. Direct uses greedy decoding, Original uses the previous splice planner and JSON uses the new one. The ratios divide baseline time by JSON time within each pair before taking the median. Wins compare JSON to Original. Compare settings within one row because changing the prompt can change the answer length.

| Model | Task | Exact output | Direct | Original | JSON | vs direct | vs original | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | CSV | Pass | 3.84 | 3.73 | 2.25 | 1.79× | 1.61× | 6/6 |
| Qwen2.5 1.5B | Python without example | Fail | 3.94 | 3.91 | 2.60 | 1.55× | 1.55× | 6/6 |
| Qwen2.5 1.5B | Python with example | Fail | 4.21 | 4.50 | 3.16 | 1.32× | 1.46× | 6/6 |
| Qwen2.5 1.5B | Python with example, new list | Fail | 4.29 | 4.29 | 2.58 | 1.62× | 1.64× | 6/6 |
| Qwen3 4B | CSV | Pass | 8.23 | 8.22 | 5.31 | 1.52× | 1.62× | 6/6 |
| Qwen3 4B | Python without example | Fail | 9.25 | 8.93 | 5.82 | 1.60× | 1.49× | 6/6 |
| Qwen3 4B | Python with example | Pass | 10.11 | 10.13 | 6.85 | 1.50× | 1.48× | 6/6 |
| Qwen3 4B | Python with example, new list | Pass | 9.72 | 9.97 | 6.24 | 1.51× | 1.59× | 6/6 |

Within each CPU path, all three settings reproduced the same token IDs, text, stop reason and every committed vocabulary score. The exact output column also checks the answer against the requested format and contents. Large groups can make streamed text arrive in bursts. On the Qwen2.5 CSV request, the median longest pause grew from 73 ms with direct decoding to 429 ms with JSON splice. On Qwen3 4B it rose from 99 ms to 1,176 ms. Use this setting for batch conversions where total time matters most. See the [original measurements](results/desktop/row-forecast/json/captures.json) and [example measurements](results/desktop/row-forecast/examples/captures.json) for AVX2 checks, time to first visible text and the longest pause between chunks.

### Forecast a JSON list

When the input is a column of names or labels, use `--schema-forecast` in place of `--draft schema` to minimize the wait for the whole list. For example, after downloading `qwen3-0.6b`, put one name per line in `names.txt` and run this in Bash.

```sh
python3 scripts/local.py qwen3-0.6b "Turn this list into a JSON array of strings, one string per line. Preserve spelling and order. Return only the JSON.

$(cat names.txt)" --schema tests/qwen/string-list.json --schema-forecast \
  --ctx 2048 --threads 3 --batch-threads 3 --steps 256
```

This preset also supports `qwen2.5-1.5b`. It selects mapped weights and full vocabulary scoring on the bundled CPU server. The [early guess](results/desktop/grammar-qwen/forecast/README.md) needs at least four lines. The first three values must be distinct printable ASCII strings that need no escaping. The model must first open a quoted value in an indented array. A [Markdown opening](results/desktop/grammar-qwen/forecast/fence/README.md) can precede the array.

By default, guesses can grow to 31 and then 63 tokens after the source matches the answer format. The larger limit also applies to literal grammar guesses. Standard error reports which source guesses the server proposed. The model checks every token and can reject the whole guess. In the [reverse-order test](results/desktop/grammar-qwen/forecast/fence/serve/summary.md), Qwen3 rejected all 12 early tokens and made the same mistake as direct decoding.

On a running server, the median combined time for a names list and a labels list fell from [3.05 to 2.40 seconds on Qwen3](results/desktop/grammar-qwen/forecast/serve/summary.md) and [6.66 to 5.55 on Qwen2.5](results/desktop/grammar-qwen/forecast/fence/serve/summary.md). The Qwen3 timing predates the Markdown change. Its forward lists used the same proposals in both versions.

In [fresh commands](results/desktop/grammar-qwen/forecast/command/summary.md) for 24 names with three Linux workers, each model finished sooner in three of four pairs against `--draft schema --draft-tokens 15 --weights mapped`. The median longest pause rose from 217 to 450 ms on Qwen3 and from 309 to 746 ms on Qwen2.5. To shorten those pauses, add `--draft-tokens 31` to `--schema-forecast`. Use 15 to keep the early guess and cap each proposal at 15 tokens. Allow at least one more token than the limit in both `--ctx` and `--ubatch-size`.

With a [31-token limit](results/desktop/grammar-qwen/forecast/stream/summary.md), the longest pause was shorter than with 63 tokens in 14 of 16 comparisons on running servers. Median total time for both lists was 2.49 seconds at 31 and 2.50 at 63 on Qwen3. Qwen2.5 took 5.34 seconds at 31 and 5.16 at 63. The [launcher checks](results/desktop/grammar-qwen/forecast/stream/command/summary.md) cover all three limits and the default.

## Comparing individual CPU changes

`check_lossless.py` and `bench_layouts.py` accept the same `--operators` list. Join operations with `+` to test a combination. The first script compares all FP32 logits at fixed token histories. The second tests elapsed time, checks generated IDs, and rotates which server goes first. It adds a baseline to the requested variants. Use a multiple of the total number of variants for an even count, or twice that for an odd count.

| Operator | Applies to | Effect |
|---|---|---|
| `rows` or `rms` | All models | Distribute independent rows. The latter also certifies a vector reduction and recomputes ambiguous means. |
| `router` | Qwen4, Inkling | Bound the top eight using eight column maxima and preserve the original sort for uncertain ties. |
| `kv` | All models | Share each widened key and value across two or three query heads. |
| `union`, `fullset` or `qsa` | Qwen4 | Tighten pool-list padding, also skip ranking a full set, or additionally bound visibility using only the mask. See [the derivation](results/desktop/matrix-methods.md#qwen4-sparse-attention). |
| `kv+cache2`, `kv+cache4` or `kv+cache8` | Qwen4 | Share 32 cells across eight prompt tokens and two, four or eight heads. |
| `long` | Qwen4 | Pack adjacent Q8_0 rows on diagonals for batches of at least 256 tokens, carrying partial sums across wide matrices. |
| `stream8`, `stream5` and `+ahead` | Qwen4, Inkling | Stream eight-bit rows, five-bit rows on Inkling, or add bounded prefetching. |
| `records` or `split` | Q4_K matrices | Make an extra in-memory copy with 24-bit scale records. `split` also pairs two rows per byte for an [exact integer dot product](results/desktop/matrix-methods.md#keeping-the-reduction-order-while-sharing-work). Each variant can require many GiB. |
| `delta` | Qwen4, Qwen3.8 | Reuse the updated recurrent state for the next key projection. |
| `streams` or `sigmoid` | Qwen4 | Combine four residual streams. The latter also checks a corrected vector sigmoid against the CPU library. |
| `depth`, `depth+planes`, `conv`, `pair` | Inkling | Fuse depth attention, change its scratch order, use the four-tap convolution or produce both normalized controller inputs together. |
| `gate`, `rank` or `short` | Inkling | Fuse controller operations, then include the rank-64 projections or compact eligible weights. Add `+index` to test a corrected vector tanh. |

The vector sigmoid and indexed tanh build their checks when first used. Their setup cost can outweigh any benefit on a short request. Each falls back to scalar evaluation outside the checked domain. The [matrix notes](results/desktop/matrix-methods.md) explain the tests and the chosen arithmetic.

```powershell
& $py scripts\check_lossless.py qwen4 --operators rms delta rms+delta --out local-runs\q4-ops-check
& $py scripts\bench_layouts.py qwen4 --operators rms delta rms+delta --inputs 32 256 1024 --outputs 8 --rounds 8 --out local-runs\q4-ops-time
& $py scripts\bench_layouts.py inkling2 --operators depth+conv+rms depth+conv+rms+rank depth+conv+rms+short --rounds 8 --out local-runs\ink-ops-time
& $py scripts\bench_layouts.py qwen4 --panels carry --inputs 32 512 --outputs 8 --rounds 8 --out local-runs\q4-carry
& $py scripts\bench_layouts.py inkling2 --core-groups 1x0 0x1 1x1 --rounds 8 --out local-runs\ink-groups
```

**Choose a Q8 layout by core type.** The [panel timings](results/desktop/cache.md#packing-q8_0-weights-or-inputs) include input and weight preparation. The optional `LLMCPU_Q8_CORES=1` and `2` modes read [CPUID leaf 1A](https://cdrdv2-public.intel.com/874239/252046-082-sdm-change-document.pdf#page=190) once per worker. On this processor, P-cores pack weights diagonally or transpose eight inputs at widths 1,024 through 2,304. E-cores transpose whole groups of eight up to 16 or 32 inputs respectively. Unknown core types keep the original policy. Both presets in the comparison enable `LLMCPU_K_CHUNK=1` for wide diagonal products. Run `scripts/check_lossless.py qwen4 --operators long core16 core32 --prefixes 32 509 2041` to check the score vectors before measuring with `scripts/bench_layouts.py qwen4 --operators long core16 core32 --inputs 32 128 512 2048 --outputs 8 --rounds 4`.

To test a single Qwen4 draft length with identical inputs and accepted guesses, run `scripts/bench_layouts.py qwen4 --transpose-mtp 3 --inputs 32 256 --outputs 64 --rounds 6`. The [assembly comparison](results/desktop/matrix-methods.md#transposing-only-the-small-input) includes the original layout, two half-registers and transposed inputs. `LLMCPU_Q8_TRANSPOSE=1` selects pairs, `2` selects groups of four and `3` selects both. Add `4` for triples, `8` for five, `16` for six, `32` for seven and `64` for eight positions. `127` selects [every verified width](results/desktop/verification-join.md). These settings change the runtime layout of activations, with no extra file preparation.

Use `--trim-mtp 7` or `--trim-mtp 15` in place of `--transpose-mtp 3` to compare the layouts when the controller can [change the proposal length](results/desktop/layouts-rolling15.md). The transposed paths won 31 of 32 pairs at those limits. The [per-core prompt comparison](results/desktop/layouts-worker.md) did not show a clear advantage over diagonal packing on long inputs.

For Q8_0 prompts with at least 192 positions, `LLMCPU_Q8_REUSE=1` schedules successive strips of 64 output rows against the same set of inputs. Modes `2` and `3` let E-cores take smaller strips of 16 or 32 rows. A worker reuses only its own packed inputs from the same product. [All three schedules matched](results/desktop/lossless-reuse.md) at prefixes of 248, 509 and 2,041 tokens. Use `scripts/bench_layouts.py qwen4 --operators reuse reuse16 reuse32 --inputs 256 512 2048 --outputs 8 --rounds 4`.

Use `--transpose-mtp 3 --twin --rounds 12` to [compare one and two output rows](results/desktop/layouts-twin.md). `LLMCPU_Q8_TWIN=1` shares the correction. Mode `2` also converts signed sums directly on wide P-core products. Both require the four-position bit of `LLMCPU_Q8_TRANSPOSE`. The one-row implementation was faster for complete requests.

`--transpose-mtp 3 --sliced --rounds 8` tests splitting the inner dimension into [smaller inputs and partial sums](results/desktop/matrix-methods.md#fitting-wide-inputs-in-l1). `LLMCPU_Q8_SLICE=1` enables it for wide P-core products with transposed inputs. It matched the original scores and lost more complete requests than it won.

For an [ordered BF16 lookup across multiple guesses](results/desktop/matrix-methods.md#sharing-a-reversible-bf16-lookup), run `scripts/bench_layouts.py qwen4 --transpose-mtp 3 --bf12 --inputs 32 256 --outputs 64 --rounds 6`. With the BF16 sidecar and ordered verification, `LLMCPU_BF12_GROUP=1` enables pairs, `2` enables triples and `3` enables both. Test scores with `scripts/check_verification.py qwen4 --bf12 --prefixes 1 248 509 --widths 2 3 4 5 7 8 16`.

For separate scheduling tests use `--diagonal` to share activation broadcasts across neighboring rows, `--panels shape` to select Q8 tiles by dimension, or `--panels carry` to retain all partial sums between chunks of a long inner dimension. The BF16 staging options are `--panels weights tokens balanced`. With `--core-groups` each number is a worker count per expert for Q4_K and Q5_0/Q8_0 respectively. Zero keeps the original scheduler for that type.

## AVX-512 on the desktop

Use the normal build on Windows or Linux. The [CPU check](src/desktop/cpu.hpp) requires AVX-512F, DQ, BW, VL, VNNI and OS support for the mask and ZMM registers before using the [wide kernels](src/desktop/kquants_vl.S). AVX-VNNI is a separate feature. On processors such as Zen 4 that expose only AVX-512 VNNI, the runtime can also use EVEX encodings of the 256-bit dots.

Set these environment variables **before starting a new process**. The CPU check runs once.

| Setting | Quantized products |
|---|---|
| Default | Full-width kernels where supported, then 256-bit VNNI or AVX2 |
| `LLMCPU_AVX512=256` | Keep 256-bit VNNI on either instruction set and disable the full-width kernels |
| `LLMCPU_AVX512=0` | Disable all AVX-512, including VL. AVX-VNNI remains available if supported |
| `LLMCPU_VNNI=0` | Disable VNNI. Use AVX2 for Q4_K and Q5_K products, Q6_K prompt tiles and Q8_K activation conversion |
| `LLMCPU_RAW_Q4=0` | Disable the new Q4_K products for the original GGUF layout |
| `LLMCPU_FOLD4=0` | Disable the Q4_K prompt tiles while keeping the new single-position and short-batch products |
| `LLMCPU_RAW_Q5=0` | Use GGML's original Q5_K dots during generation and short batches |
| `LLMCPU_FOLD5=0` | Use GGML's original tiled Q5_K products for dense and routed prompts |
| `LLMCPU_FOLD6=0` | Disable dense and routed Q6_K prompt tiles on all CPU paths |
| `LLMCPU_FOLD_ROUTES=0` | Leave the tiled expert products to GGML while keeping dense prompt tiles |
| `LLMCPU_Q8K_QUANT=256` | Limit Q8_K activation conversion to AVX2. Use `0` to restore the original conversion |
| `LLMCPU_NO_Q8_TILE16=1` | Disable the [16-position Q8_0 prompt tile](results/desktop/q8-prompts.md) while keeping the smaller AVX-512 kernels |
| `LLMCPU_Q8_ONE_GRAIN=0` | Give each worker a fixed set of Q8_0 output rows. The [shared queue](results/desktop/q8-rows.md) defaults to at most 128 rows per job. Accepted limits are multiples of 8 from 32 to 4096 |
| `LLMCPU_Q8_ONE_AVX2=0` | Use the previous single-token Q8_0 implementation when VNNI is unavailable or disabled |
| `LLMCPU_Q8_ONE_VNNI=0` | Use the previous sequential Q8_0 implementation for 256-bit VNNI generation |
| `LLMCPU_Q8_PROMPT_AVX2=0` | Disable the AVX2 Q8_0 prompt kernel independently of generation |
| `LLMCPU_NO_MXFP4=1` | Keep the original MXFP4 matrix products while allowing other CPU kernels |
| `LLMCPU_NO_MX_PACK=1` | Use the original MXFP4 packer on load, independently of the matrix products |
| `LLMCPU_STOCK=1` | Select the original CPU control in direct binary invocations. Use `--backend stock` with the launcher |

Run `check-kquants --features` to inspect the selection. `VNNI_512` means full-width kernels are available. `VNNI_VL` means the 256-bit kernels need EVEX. In `LLMCPU_TRACE=1` logs the historical `AVX-VNNI` operator labels are retained for report compatibility. Look for `VNNI encoding AVX-512VL` and the separate `AVX-512 VNNI` events to identify the encodings used. See the [Zen 4 checks](results/desktop/avx512.md).

Run `check-kquants` with default settings for the full suite. Some tests require optimized dispatch. The separate `LLMCPU_STOCK=1 check-kquants --stock` check verifies disabled dispatch and compares the replay controller against independent single-column ggml projections. For model-level checks use `check-desktop-logits` in both modes.

**Read Q4_K directly.** Use `--weights mapped` for the original GGUF layout. The [four-model comparison](results/desktop/mapped-q4.md) covers AVX2, 256-bit VNNI and AVX-512. Repacking is still faster on some models and can change the order of floating-point operations. Choose the same layout when checking outputs. Run `check-kquants --raw-q4` for the direct products and `check-kquants --q8k-quant` to isolate activation conversion. The [benchmark runner](scripts/bench_avx512.py) accepts `--no-repack --include-avx2` to time all three paths on an AVX-512 VNNI CPU, or `--no-repack --only-avx2` on an AVX2 CPU.

### Four-row decoding for mapped Q4_K

For ordinary one-shot or interactive chat, use `--tuned-ops` with either packaged Q4_K_M model below. The launcher selects mapped weights and reports whether four-row decoding ran. To compare with plain chat, replace `--tuned-ops` with `--weights mapped` so the weight layout stays the same.

~~~sh
python3 scripts/local.py qwen2.5-1.5b "Explain how a CPU cache helps." --threads 3 --tuned-ops
python3 scripts/local.py qwen3-4b "Explain how a CPU cache helps." --threads 3 --tuned-ops
~~~

The preset respects `LLMCPU_Q4_GEMV4=0`. It leaves benchmark and JSON Lines profiles alone. On Qwen3 4B the preset also requests prompt and decode attention. A [separate command comparison](results/desktop/avx512/q4-decode/command/summary.md) timed ordinary chat with a 192-token limit and allowed natural stops. Both settings used mapped weights with three Linux workers. The first-byte column gives the median paired ratio from launch, with values above one favoring tuning. The times include startup through process exit.

| Model | Request | Output tokens | Finish | First byte ratio | Plain | Tuned | Tuned wins |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | CPU cache | 49 | stop | 1.052× | 2.55 s | 2.43 s | 4/4 |
| Qwen2.5 1.5B | Library news | 192 | length | 1.021× | 9.07 s | 8.58 s | 4/4 |
| Qwen3 4B | CPU cache | 77 | stop | 1.029× | 7.98 s | 7.10 s | 4/4 |
| Qwen3 4B | Library news | 95 | stop | 0.970× | 12.81 s | 12.42 s | 3/4 |

Both settings matched in the separate score and answer checks on AVX-512 and AVX2. The library prompt reached the 192-token limit on Qwen2.5 in both settings. On Qwen3 4B it used tuned attention too, so the comparison combines two changes. For that prompt, Qwen3 4B finished sooner in three of four pairs, but the median wait for the first byte rose from 4.22 to 4.36 seconds and the overall result varied with launch order.

For longer answers on AVX-512 VNNI, try the following on Linux. Replace `qwen3-4b` with `qwen2.5-1.5b` to use the smaller model.

~~~sh
LLMCPU_Q4_GEMV4=1 python3 scripts/local.py qwen3-4b "Explain how a CPU cache works." \
    --weights mapped --ctx 2048 --threads 3 --batch-threads 3 --steps 128
~~~

The [four-row kernel](src/desktop/q4rows_512.inc) shares the prepared input vector across four streams of consecutive Q4_K rows. It runs on dense, contiguous projections of a single input with at least eight rows per strip. It keeps the original dot product and rounding order. Any remaining rows use the single-row kernel. Prompt groups, routed experts, repacked matrices and AVX2 keep their existing paths. Omit `LLMCPU_Q4_GEMV4` to compare.

In [six pairs per model](results/desktop/avx512/q4-decode/four/summary.md) on three Linux CPU workers, the first-to-last token interval improved in every pair. Each trial sums the times for two requests on a running server, with 48 and 64 output tokens. The table gives median intervals in seconds and median paired speedups.

| Model | Generation before | Four rows | Generation speedup | Full request speedup | Full request wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 4.74 | 4.04 | 1.127× | 1.075× | 4/6 |
| Qwen3 4B | 11.42 | 9.45 | 1.205× | 1.131× | 6/6 |

Full requests include the first-token wait. Its median sum rose from 1.86 to 2.07 seconds on Qwen2.5 and from 4.52 to 4.79 on Qwen3 4B. The Qwen2.5 result also varied with test order.

Both settings matched all 17,320,704 vocabulary scores per model. A separate AVX2 check confirmed the fallback. The [Windows assembly entry](results/desktop/avx512/q4-decode/four/windows/README.md) was tested on Linux using the Microsoft x64 calling convention. Native Windows timing is still open.

A [prefetch experiment](results/desktop/avx512/q4-decode/four/prefetch/models/README.md) tested two ways to request the next cache lines in these four streams. The six-block hint improved the median paired generation rate by 7.6% on Qwen2.5 and 3.9% on Qwen3 4B. It won [four of six generation pairs on Qwen2.5 and three of six on Qwen3](results/desktop/avx512/q4-decode/four/prefetch/models/summary.md). On Qwen3 the median sum of the two first-token waits rose from 4.59 to 4.95 seconds. Both gains varied with launch order. The ordinary kernel leaves these hints off. The [Windows calling convention and object checks](results/desktop/avx512/q4-decode/four/prefetch/models/windows/README.md) ran on Linux.

### Two simultaneous Qwen2.5 requests

On AVX-512 VNNI, the server can read four streams of Q4_K rows when exactly two inputs need the same dense projection. Set `LLMCPU_Q4_TWO=split` in the server environment to try it, or `LLMCPU_Q4_TWO=t0_2` to also prefetch two blocks ahead. The default is off. Repacked weights, individual requests with a single input, expert calls and two-input tails of longer prompts keep their existing kernels. The [test driver](results/desktop/avx512/q4-decode/two/streams/serve/pairs.py) sets this variable directly when launching the server. The JSON Lines launcher filters inherited kernel settings.

The [two-request comparison](results/desktop/avx512/q4-decode/two/streams/serve/summary.md) used a running Qwen2.5 1.5B server with three Linux workers, the mapped Q4_K_M download and two 256-token slots. One client submitted 49 input tokens and the other 174. Each received 64 tokens. We ran all six orders, switching which prompt went to the first slot on alternate rounds.

| `LLMCPU_Q4_TWO` | Both first tokens (s) | Later first to later last (s) | Both complete (s) | Combined tokens/s | Paired ratio | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unset | 1.204 | 3.133 | 4.347 | 29.45 | 1.000× | — |
| `split` | 1.348 | 2.833 | 4.190 | 30.55 | 1.089× | 6/6 |
| `t0_2` | 1.236 | 2.830 | 4.096 | 31.25 | 1.103× | 5/6 |

The plain split loop won all six comparisons with the default through completion. It took longer to deliver both first tokens in four runs. Prefetch beat `split` through completion in two runs. The [selection rule](results/desktop/avx512.md#which-settings-merit-a-client-test) favors `split` for the client trial.

The times are medians. Combined throughput includes prompt processing and excludes startup. Paired ratios divide the default time to complete both requests by the corresponding time with the option enabled. The two streams can finish in either order. Every run combined at least 60 of the 63 decode steps after the initial predictions. Both options reproduced all 19,447,808 scores from the one-slot check on each CPU path. AVX2 kept its original kernel. The [Windows calling convention checks](results/desktop/avx512/q4-decode/two/streams/serve/windows/README.md) ran on Linux.

### Sharing Q4_K weights on AVX2 and 256-bit VNNI

Set `LLMCPU_Q4_RAW_BATCH=1` on the server to let two to eight inputs share an unpacked row of mapped Q4_K weights. Each input keeps its own accumulation. The default is off. The full-width AVX-512 path, single inputs and repacked weights keep their existing kernels. The [test driver](results/desktop/avx2/q4-shared/two/pairs.py) sets the option at server launch. The JSON Lines client filters inherited kernel settings.

In a [Qwen2.5 1.5B test](results/desktop/avx2/q4-shared/two/summary.md) with two simultaneous clients, both asked for 64 tokens on a warm server. We compared separate weight reads to grouped reads on the same three Linux workers. The arrows show median times in seconds. Ratios compare paired intervals, with larger values favoring grouping. Generation runs from the later first token to the later final token.

| CPU path | Both first tokens | Both complete | Generation ratio | Wins | Full ratio | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX2 | 1.55 → 1.44 | 5.59 → 5.00 | 1.200× | 8/8 | 1.166× | 7/8 |
| 256-bit VNNI | 1.50 → 1.51 | 5.40 → 4.84 | 1.200× | 7/8 | 1.134× | 7/8 |

Each setting matched its one-slot reference on 19,447,808 scores, including a separate check of the unchanged full-width path. These measurements use one AMD EPYC 9V74 host. The 256-bit VNNI run used AVX-512VL. Results on other CPUs can differ. The [Windows x64 checks](results/desktop/avx2/q4-shared/two/windows/README.md) used adapters and object inspection on Linux. Under [Haswell emulation](results/desktop/avx2/q4-shared/two/emulation/README.md) the same executable passed all 36 Q4_K graph checks with the option off and on.

### Four simultaneous Qwen2.5 requests

Set `LLMCPU_Q4_FOUR=1` on the server to read each Q4_K weight block once for four active inputs on AVX-512 VNNI. This opt-in kernel handles complete dense projections with exactly four inputs and contiguous, unpacked weights. Repacked weights, expert calls, other widths and partial prompt groups retain their existing paths. On AVX2 and 256-bit VNNI, the [shared row kernel](#sharing-q4_k-weights-on-avx2-and-256-bit-vnni) can handle four inputs.

The [four-client trial](results/desktop/avx512/q4-decode/four-inputs/serve/summary.md) measured a running server with the mapped Qwen2.5 1.5B Q4_K_M file, three workers and four 256-token slots. Requests had 38, 46, 49 and 174 prompt tokens. Each returned exactly 64 tokens with early stopping disabled. The [driver](results/desktop/avx512/q4-decode/four-inputs/serve/four.py) sets both switches. The CPU selects which kernel runs.

| CPU path | All first tokens (s) | All complete (s) | Generation ratio | Wins | Full ratio | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 VNNI | 2.09 → 2.20 | 7.36 → 7.00 | 1.109× | 6/8 | 1.059× | 6/8 |
| AVX2 | 2.58 → 2.47 | 10.52 → 8.11 | 1.427× | 8/8 | 1.346× | 8/8 |
| 256-bit VNNI | 1.97 → 1.90 | 7.65 → 6.28 | 1.282× | 8/8 | 1.210× | 8/8 |

Arrows compare median times with both switches off and on. Ratios above one favor tuning and use paired times within each round. Generation runs from the last client receiving its first token to the last token arriving. All three paths ran on one EPYC 9V74. The 256-bit VNNI path used AVX-512VL. Each setting reproduced its one-slot reference on all 38,895,616 scores. [Windows x64 checks](results/desktop/avx512/q4-decode/four-inputs/serve/windows/README.md) ran on Linux.

### Processing 16 weight rows at a time

On AVX-512 VNNI, try a 16-row by 8-input tile for processing a prompt with the original mapped Q4_K weights. The ordinary tile handles eight weight rows and 16 inputs. With the wider tile, each vector lane accumulates one output row and VNNI can multiply by the signed input bytes directly.

~~~sh
LLMCPU_FOLD4_W16=1 python3 scripts/local.py qwen2.5-1.5b "What is a cache miss?" \
    --weights mapped --ctx 2048 --threads 3 --steps 64
~~~

The [selector](results/desktop/avx512/q4-prompt/wide/README.md) uses the wider tile only for eligible shapes. The [comparison](results/desktop/avx512/q4-prompt/wide/summary.md) measured two prompt groups. Short contains 8, 16, 24 and 32 tokens. Long contains 128, 256, 512 and 697. Times are summed by group within each launch. Arrows give median server prompt rates. Ratios compare times before and after the switch within each pair. Above one favors the new tile. The client measures time to the first token separately.

| Model | Prompts | Processing tokens/s | Processing ratio | Wins | First-token ratio | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | Short | 103.1 → 130.8 | 1.280× | 6/6 | 1.275× | 6/6 |
| Qwen2.5 1.5B | Long | 194.0 → 203.1 | 1.048× | 5/6 | 1.049× | 5/6 |
| Qwen3 4B | Short | 41.5 → 54.6 | 1.289× | 6/6 | 1.287× | 6/6 |
| Qwen3 4B | Long | 74.6 → 78.2 | 1.040× | 5/6 | 1.040× | 5/6 |

All runs used one slot and three workers on Linux. The clocks exclude model loading and tokenization. Both settings matched the original scores, tokens and output text in separate AVX-512 and AVX2 checks on each model. The inputs include prompt fragments and each response was limited to four tokens.

The clearest gains were on the shortest prompts. The 8-token case ran about 1.65× as fast on each model. At 512 tokens Qwen2.5 was about 3% slower, and at 697 tokens Qwen3 won only three of six pairs. Check your prompt lengths before enabling this setting for a whole server.

### Four-row decoding for mapped Q5_K

For longer replies on Qwen2.5 1.5B Q5_K_M, rebuild the desktop runtime and try four rows at a time on AVX-512 VNNI. From the repository root on Linux, run the following commands.

~~~sh
python3 scripts/fetch_desktop.py qwen2.5-1.5b-q5
LLMCPU_Q5_GEMV4=1 python3 scripts/local.py qwen2.5-1.5b-q5 "What is a CPU cache?" \
    --weights mapped --threads 3 --ctx 2048 --steps 64
~~~

Omit `LLMCPU_Q5_GEMV4` for the single-row decoder. The [kernel](src/desktop/q5four_512.inc) shares one prepared activation across four weight rows and preserves the rounding of the linked dot product. It applies to single-input dense projections with consecutive Q5_K blocks. Leftover rows still use the original dot product. The switch has no effect on AVX2.

In the [eight-pair comparison](results/desktop/avx512/q5-decode/four/summary.md), each server ran a fixed 48-token question and a 64-token newsletter task on three workers. Generation covers the 110 tokens after the first token of each answer. The rates divide 110 by the median generation time. Ratios compare times within pairs before taking the median. Complete requests include prompt processing. All clocks exclude server launch, tokenization and the warm-up.

| Model | Single row, tokens/s | Four rows, tokens/s | Generation ratio | Wins | Complete ratio | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | 27.25 | 33.68 | 1.218× | 8/8 | 1.171× | 8/8 |
| Danube3 500M | 80.76 | 82.27 | 1.036× | 5/8 | 1.002× | 4/8 |

The median combined wait for the first tokens on Qwen2.5 rose from 1.65 to 1.73 seconds. The complete requests fell from 5.86 to 4.94 seconds. Danube3 showed little change in total time. Within each CPU path, both settings matched all 23,543,808 checked vocabulary scores across the models. The [Windows x64 calling-convention tests](results/desktop/avx512/q5-decode/four/windows/README.md) ran on Linux.

### Other mapped layouts

**Use the smaller Q4_0 downloads.** Run `python3 scripts/fetch_desktop.py qwen2.5-1.5b-q4-0`, then `python3 scripts/local.py qwen2.5-1.5b-q4-0 "Explain a cache miss." --weights mapped`. Both this file and `smollm2-135m-q4-0` support direct generation and prompt processing on AVX2, 256-bit VNNI and AVX-512 VNNI. The [Q4_0 and Q5_0 comparison](results/desktop/mapped-q40.md) includes the mixed `smollm2-135m` file. Use `check-kquants --raw-q40` and `check-kquants --raw-q50` for the product tests. For full-model timings add `--no-repack --include-avx2` and either `--compare-q40` or `--compare-q50` to the benchmark command.

For Q4_0 with at least eight input positions, the [AVX2 and 256-bit VNNI prompt kernels](results/desktop/q40-prompts/README.md) are on by default for eligible mapped matrices. Set `LLMCPU_Q40_PROMPT_256=0` to keep single-token acceleration and disable these prompt kernels. Use `--no-repack --compare-q40-prompt` with `scripts/bench_avx512.py` to compare on and off at each width. On an AVX2-only CPU, add `--only-avx2`. The [warm request test](results/desktop/q40-prompts/requests.md) measures first-token and completion latency with the same weights and single-token kernel in each pair.

For the 101 MiB `smollm2-135m` download, use `--weights mapped` to run its 166 Q5_0 matrices directly. The [Q5_0 prompt benchmark](results/desktop/q50-prompts/README.md) measured 1.28× and 1.21× faster warm completions on AVX2 and 256-bit AVX-512VL respectively for a 128-token prompt and 16 outputs. Set `LLMCPU_Q50_PROMPT_256=0` to disable only the narrow prompt kernels. Use `--no-repack --compare-q50-prompt` with `scripts/bench_avx512.py` for paired measurements.

**Run Q5_K_M models.** The [Q5_K comparison](results/desktop/mapped-q5.md) covers Danube3 500M and Qwen2.5 1.5B. Run `check-kquants --raw-q5` for single positions and short batches and `check-kquants --fold5` for prompt tiles. These products work with the files as downloaded. No separate cache or conversion step is needed.

```sh
python3 scripts/fetch_desktop.py danube3-0.5b-q5
python3 scripts/local.py danube3-0.5b-q5 "What is the capital of France?" --weights mapped --ctx 1024 --steps 24
python3 scripts/bench_avx512.py danube3-0.5b-q5 --threads 3 --no-repack --include-avx2 --compare-q5 --out local-runs/q5.json
```

Use [bench_avx512.py](scripts/bench_avx512.py) with a local Q4_K_M model to compare the available kernels. For Q5_K_M, add `--compare-q5`. This also repeats each CPU path with both Q5_K kernels disabled. The script checks all logits from 456 positions before timing prompt processing and generation separately. `--include-avx2` adds an AVX2 run to the rotation. On a machine without AVX-512 VNNI, use `--only-avx2` instead. For a full rotation, leave `--rounds` unset. Select the right binary directory for your build.

```sh
python3 scripts/bench_avx512.py ./model.gguf --bin-dir build/linux/bin --threads 4 --include-avx2 --out local-runs/kernels.json
```

For independent verification, [build a second checker](results/desktop/mxfp4.md#reproduce) with `-DLLMCPU_REFERENCE_ONLY=ON` in a separate directory and add `--reference-dir build/upstream/bin`. This runs the same 456 inputs through the unmodified b13171 backend and requires identical scores before benchmarking. Use matching weight layouts on both sides. On [GPT-OSS 20B](results/desktop/mxfp4.md#independent-layout-check), switching between the original GGUF and CPU-repacked weights changed 61 upstream top choices.

Use `--check-only` to compare scores without running timings. To measure a change between two AVX-512 builds, add `--previous-avx512-dir` with the directory holding the earlier binaries. This requires each build to run a full-width kernel. The [four independent checks](results/desktop/avx512.md#independent-checks-on-four-ggufs) include the executable and GGUF digests.

```sh
python3 scripts/bench_avx512.py qwen3-0.6b --threads 3 --reference-dir build/upstream/bin --check-only --out local-runs/independent.json
```

Use `--no-repack` to compare the original row-major weights on a model with a supported wide kernel, such as Q8_0. Every checker and timed run must confirm that layout. Compare results within a layout because repacking can change FP32 reduction order.

To compare a GPU on the same host, supply a separate b13171 CUDA build with CUDA graphs enabled. The optional control checks that CUDA0 holds every repeating layer and the output layer. It requires evidence of CUDA graph execution in both workloads during a separate preflight. The timed runs use the same GGUF, context options, warmups, thread count and token counts. CPU logit equality is checked separately. The CUDA result measures throughput only. A CPU-only binary fails the CUDA preflight. Actual CUDA performance requires a run on GPU hardware.

With `--cuda-dir`, the first prompt and generation samples can include CUDA graph capture. Each timed CPU and GPU process runs one extra repetition per workload after the normal `llama-bench` warmup. The runner excludes the first sample of each workload from the statistics and saves its duration in `discarded_first_ns` by round and mode. `--repeats` counts the retained samples.

```sh
python3 scripts/bench_avx512.py ./model.gguf --bin-dir build/linux/bin --cuda-dir /path/to/b13171-cuda/bin --threads 4 --prompt 128 --generate 32 --repeats 3 --out local-runs/cpu-cuda.json
```

### Automatic attention for Qwen3 0.6B

On Linux, try an ordinary question with the `qwen3-0.6b` Q8_0 download.

~~~sh
python3 scripts/local.py qwen3-0.6b "What does the author recommend?" --context-file notes.txt --threads 3
~~~

The launcher automatically requests the attention kernels for plain one-shot and interactive chat with three or four CPU workers. The prompt and generation worker counts must agree. Use a context of 2,048, 4,096 or 8,192 positions. Automatic selection keeps your weight layout and batch sizes. The kernels check CPU support and the attention shape at runtime. The launcher reports which ones ran on standard error.

Use `--plain-ops` to turn off automatic selection. Explicit settings still apply. Benchmarks, drafts, additional models, custom microbatches and environments with `LLMCPU_`, `LLAMA_` or `GGML_` controls skip automatic selection. A prepared pack also skips it with `--weights auto`. You can still request `--tuned-ops` explicitly.

Before automatic KV paging, the [launcher test](results/desktop/avx512/prompt-attention/automatic/summary.md) timed the wait for the first answer byte from a fresh process at 4,096 positions with the `repack` loading policy. It compared a short question and a question about an article. The table gives median times and median paired ratios. Above one favors automatic selection.

| Workers | Prompt | Plain | Automatic | Paired ratio | Automatic wins |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | Short | 1.241 s | 1.489 s | 0.990× | 2/4 |
| 3 | Article | 19.035 s | 15.749 s | 1.208× | 4/4 |
| 4 | Short | 1.103 s | 0.877 s | 1.458× | 2/4 |
| 4 | Article | 14.401 s | 12.105 s | 1.254× | 4/4 |

At a fixed worker count and CPU path, both settings matched on vocabulary scores, token IDs and answer text, including the follow-up conversation. The short prompt used neither extra kernel. In a [64-launch follow-up](results/desktop/avx512/prompt-attention/automatic/short/README.md), automatic selection won only 4 of 16 short pairs on three workers and 9 of 16 on four. On three workers, the median wait rose from 604 to 801 ms. The benefit of the attention kernels here is for the article. The following section measures a separate way to speed up short questions. For repeated short questions, keep an interactive session open to avoid paying startup costs every time.

**Keep the worker count fixed when comparing results.** Changing it can change the model's answer. In the AVX-512 follow-up the model had to name the mode assigning 100% of misses to host computation. The [source article](results/desktop/experts.md) says Compute. With three workers both settings answered Mixed. With four workers both answered Compute. This single example cannot establish which worker count gives better answers overall.

### Loading large BPE vocabularies

The CPU server scans the vocabulary for special tokens during model loading. For byte-pair encoding (BPE) maps with at least 65,536 entries, the fast loader now builds a short list of possible matches. It keeps the original order and checks all control tokens. It uses the full map if allocation fails or the list would exceed 16,384 entries. For a server-level comparison, set `LLMCPU_SPECIAL_INDEX=0` to keep the original scans.

The [vocabulary checks](results/desktop/checks/special/summary.md) reproduced the stored token text, pieces, attributes, scores and ranked merges for five models. The [separate chat test](results/desktop/checks/special/command/summary.md) asks for the capital of France with three workers, a 4,096-position context and KV pages on demand. All settings generated the same two IDs and vocabulary scores on each CPU path. The chat driver changes only the server environment after the launcher chooses its settings. An environment variable set in the shell can also change the launcher's automatic choices.

| Model | Vocabulary (ms) | Ratio | Wins | First byte (ms) | Ratio | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 91.3 → 81.1 | 1.133× | 12/16 | 351.2 → 309.0 | 1.120× | 7/8 |
| Qwen2.5 1.5B | 101.9 → 84.6 | 1.164× | 12/16 | 465.9 → 465.9 | 1.021× | 5/8 |
| Qwen3 4B | 97.9 → 83.8 | 1.151× | 10/16 | 762.6 → 753.3 | 1.009× | 4/8 |

Arrows show median times with full scans and then with the index. Each ratio compares elapsed time within a pair before taking the median. Values above one favor indexing. The first-byte clock includes Python and server startup. The measurements used recently read files on Linux. The index affects startup only. On the two larger models, reversing the launch order changed which setting won on first byte. Only the 0.6B model showed a clear first-byte gain in both orders.

### Allocate the KV cache as needed on Linux

Rebuild the Linux x86-64 CPU runtime to use demand paging for short questions. For example, run these commands with the packaged models.

~~~sh
python3 scripts/local.py qwen3-0.6b "What is a CPU cache?" --threads 3 --ctx 8192
python3 scripts/local.py qwen2.5-1.5b "What is a CPU cache?" --threads 3 --ctx 8192 --tuned-ops
python3 scripts/local.py qwen3-4b "What is a CPU cache?" --threads 3 --ctx 8192 --tuned-ops
~~~

The launcher selects on-demand KV allocation for one-shot prompts up to 128 UTF-8 bytes with a limit of at most 512 generated tokens. Use 4,096 or 8,192 context positions, matching worker counts and no context file or custom masks.

* For Qwen3 0.6B, use three or four workers with `--weights repack` or automatic loading without a prepared pack. `--plain-ops` disables both automatic paging and automatic attention.
* For the two Q4_K_M models, use three workers with `--tuned-ops` and automatic or mapped weights.

Other profiles and `LLMCPU_`, `GGML_` or `LLAMA_` overrides skip this automatic choice. Explicit controls still work. To compare with the previous behavior, set `LLMCPU_KV_PAGES=0` and use `--tuned-ops` on all three models.

The [short chat test](results/desktop/kv-wide/pages/command/summary.md) launched each command in a fresh process. City asks for the capital of France. Explanation asks for two sentences about a CPU cache. Times are medians from Python launch in seconds. The two wins columns count pairs in which on-demand allocation was faster. Exit includes shutdown.

| Model | Workers | Question and context | First byte before | First byte now | Wins | Exit before | Exit now | Wins |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 3 | City, 4,096 | 0.910 s | 0.517 s | 5/8 | 1.066 s | 0.740 s | 5/8 |
| Qwen3 0.6B | 3 | City, 8,192 | 1.975 s | 0.414 s | 8/8 | 2.127 s | 0.516 s | 8/8 |
| Qwen3 0.6B | 3 | Explanation, 4,096 | 0.612 s | 0.499 s | 3/4 | 3.726 s | 3.579 s | 3/4 |
| Qwen3 0.6B | 4 | City, 4,096 | 1.030 s | 0.395 s | 7/8 | 1.178 s | 0.545 s | 7/8 |
| Qwen3 0.6B | 4 | City, 8,192 | 1.893 s | 0.381 s | 8/8 | 2.043 s | 0.480 s | 8/8 |
| Qwen3 0.6B | 4 | Explanation, 4,096 | 0.704 s | 0.381 s | 3/4 | 3.535 s | 3.164 s | 2/4 |
| Qwen2.5 1.5B | 3 | City, 4,096 | 0.594 s | 0.570 s | 5/8 | 0.700 s | 0.798 s | 4/8 |
| Qwen2.5 1.5B | 3 | City, 8,192 | 0.909 s | 0.560 s | 8/8 | 1.065 s | 0.668 s | 8/8 |
| Qwen2.5 1.5B | 3 | Explanation, 4,096 | 0.700 s | 0.749 s | 2/4 | 2.980 s | 2.694 s | 3/4 |
| Qwen3 4B | 3 | City, 4,096 | 1.520 s | 0.903 s | 8/8 | 1.733 s | 1.167 s | 8/8 |
| Qwen3 4B | 3 | City, 8,192 | 3.486 s | 0.858 s | 8/8 | 3.690 s | 1.054 s | 8/8 |
| Qwen3 4B | 3 | Explanation, 4,096 | 1.547 s | 1.279 s | 4/4 | 8.631 s | 8.540 s | 3/4 |

All 52,265,984 scores matched at the same worker count and weight layout, including on the AVX2 fallback. Longer answers spend more time generating tokens and can benefit less from a faster launch. At 4,096 positions the Qwen2.5 city question took longer to finish by separate medians and split evenly on wins. Its server peak still fell by about 110 MiB in the score check.

#### Manual control

To request on-demand allocation explicitly, set `LLMCPU_KV_PAGES=1`.

~~~sh
LLMCPU_KV_PAGES=1 python3 scripts/local.py qwen3-0.6b \
    "What is the capital of France? Reply with the city name only." \
    --ctx 8192 --threads 3 --steps 48 --tuned-ops
~~~

Compare with `LLMCPU_KV_PAGES=0`. Keep `--tuned-ops` in both commands because environment controls turn off automatic attention selection. The [allocator](src/desktop/kv_pages.hpp) reserves the usual key and value storage. Instead of filling every page at startup, Linux supplies zeroed pages as needed. This applies only to ordinary CPU KV buffers of at least 16 MiB. The model weights and other buffers keep their existing layouts. If a mapping or page reset fails, the runtime can fall back to ordinary allocation or a full clear.

The [Qwen3 0.6B comparison](results/desktop/kv-wide/pages/summary.md) used fresh launches with three workers and recently read model files. The first two time columns are medians from launch to the first answer byte. Ratios above one favor demand paging. The exit ratio includes shutdown. The last two columns give the peak resident memory seen during a separate score check on AVX-512, including model pages.

| Prompt and context | Ordinary | On demand | First byte ratio | Wins | Exit ratio | Ordinary peak | On-demand peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short, 4,096 | 0.847 s | 0.426 s | 1.964× | 10/12 | 1.598× | 1,123 MiB | 678 MiB |
| Short, 8,192 | 1.819 s | 0.474 s | 3.490× | 12/12 | 3.133× | 1,571 MiB | 678 MiB |
| Article, 4,096 | 14.350 s | 14.604 s | 0.986× | 2/4 | 0.980× | 1,150 MiB | 1,012 MiB |

Both settings matched on full vocabulary scores and answers with AVX-512 and the AVX2 fallback. The conversation check reused a cached prefix. Plan for the entire KV cache when filling a context. Long prompts can move page faults into prompt processing. For the article the median wait rose slightly and each setting won twice.

#### Transparent huge pages for the KV cache

On Linux, you can ask the kernel to back the KV mapping with transparent huge pages. This can reduce the number of address translations when the CPU repeatedly reads a long conversation. With the original Qwen3 0.6B file, try the following.

~~~sh
LLMCPU_KV_PAGES=1 LLMCPU_KV_HUGE=1 python3 scripts/local.py qwen3-0.6b \
    --weights mapped --tuned-ops --threads 3 --batch-threads 3 --ctx 8192 --ubatch-size 256
~~~

Omit `LLMCPU_KV_HUGE` for the ordinary mapping. The hint only affects this cache. Linux can ignore the request, and using larger pages can allocate memory sooner or slow the first writes. The model uses 896 MiB for a full FP16 cache of this size.

In the [measurement](results/desktop/kv-wide/pages/huge/summary.md), we checked the actual page sizes before timing. Each request reused all but the last input token. The table shows median times from the first to the seventeenth token with ordinary pages and then with the hint. Ratios divide ordinary by hinted times within each pair. Complete requests also include the first token and stream closure. Prompt setup and launch time are excluded.

| Input tokens | 16 steps (ms) | Ratio | Wins | Complete ratio | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,097 | 615.8 → 576.5 | 1.034× | 7/8 | 1.029× | 7/8 |
| 7,169 | 959.7 → 932.7 | 1.025× | 6/8 | 1.025× | 6/8 |

Large pages increased resident KV memory from 450 to 560 MiB at 4,097 tokens and from 786 to 896 MiB at 7,169. The first token at 4,097 took a median 42.37 ms with the hint and 40.75 ms without it. Consider this setting for repeated long requests when the additional memory is available.

On both the automatic AVX-512 path and the forced AVX2 path, both settings matched all 12,914,560 checked FP32 scores, answer text and token IDs.

### Reading a long Qwen3 prompt

Rebuild the bundled CPU runtime and use `--tuned-ops` for [Qwen3 0.6B](#long-context-qwen3-attention) or [Qwen3 4B](#qwen3-4b-attention). To test only the prompt operations on Linux, set `LLMCPU_FA512=1 LLMCPU_FA512_PACK=1 LLMCPU_FA512_MASK=1`. For example, use the following command with Qwen3 0.6B Q8_0 and a [file in this repository](results/desktop/row-forecast.md).

```sh
LLMCPU_FA512=1 LLMCPU_FA512_PACK=1 LLMCPU_FA512_MASK=1 python3 scripts/local.py qwen3-0.6b \
  'What are the three input field names in the first example?' \
  --context-file results/desktop/row-forecast.md --ctx 4096 --threads 3 \
  --batch-threads 3 --steps 32 --ubatch-size 256 --weights mapped
```

With all three prompt options enabled, the [combined Linux server test](results/desktop/avx512/prompt-attention/mask/rows/serve/summary.md) won every pair across six rounds at each length. On Qwen3 0.6B Q8_0 with three workers, prompt throughput improved by 13.6%, 29.9% and 46.6% at 512, 2,048 and 4,096 tokens. At 4,096 tokens the median wait to the first token dropped from 30.05 to 20.87 seconds. The server was already running. Each request processed its whole prompt.

The switches control separate operations. `LLMCPU_FA512=1` alone widens the matrix products in prompt attention. In [six matched rounds per length](results/desktop/avx512/prompt-attention/serve/summary.md), each request processed its entire prompt on a running server. At 2,048 and 4,096 input tokens the median paired gains in prompt throughput were 7.2% and 8.7%. All twelve longer pairs favored the new path. At 512 tokens the ratio was 0.993×. Each comparison used three Linux workers. Startup and loading the model are outside these times.

Adding `LLMCPU_FA512_PACK=1` [converts and transposes 16 keys at a time](results/desktop/avx512/prompt-attention/pack/README.md). It requires the first switch. In a [second comparison](results/desktop/avx512/prompt-attention/pack/serve/summary.md) both paths used the wider products. Key packing improved median paired prompt throughput by 5.5%, 8.8% and 18.2% at 512, 2,048 and 4,096 tokens, winning 16 of 18 rounds. At 4,096 tokens median first-token time fell from 26.48 to 22.28 seconds. The two experiments have different baselines.

`LLMCPU_FA512_MASK=1` checks complete 64-column tiles for uniform visibility. It can skip fully hidden tiles and avoid converting each half value in fully visible masks. Mixed tiles keep the original conversion path. The [isolated comparison](results/desktop/avx512/prompt-attention/mask/serve/summary.md) used wider products and packed keys on both sides. At 4,096 tokens the median paired throughput ratio with the mask shortcut was 1.062× with 5 wins in six pairs.

**Optional reductions on Linux and Windows.** To try the [AVX-512 maximum and softmax](results/desktop/avx512/prompt-attention/reductions/both/README.md), set `LLMCPU_FA512_MAX=1 LLMCPU_FA512_SOFTMAX=1` before a Qwen3 `--tuned-ops` command. For example, use the [article](results/desktop/experts.md) with three workers.

```sh
LLMCPU_FA512_MAX=1 LLMCPU_FA512_SOFTMAX=1 python3 scripts/local.py qwen3-0.6b \
  'What percentage of cache misses does mixed mode assign to host computation?' \
  --context-file results/desktop/experts.md --ctx 8192 --threads 3 --batch-threads 3 \
  --steps 32 --weights mapped --tuned-ops
```

These switches work independently and require the tiled prompt path. In `--tuned-ops` mode, look for `maximum` and `softmax` on standard error to see which operations ran. AVX2-only builds keep the original reductions. Rows with zeros, subnormals or NaNs use the original maximum. Rows with a nonfinite score difference or a difference larger than 86 in magnitude use the original softmax.

In PowerShell, set `$env:LLMCPU_FA512_MAX = "1"` and `$env:LLMCPU_FA512_SOFTMAX = "1"` before running `python scripts/local.py` with `--tuned-ops`. To clear them, run `Remove-Item Env:LLMCPU_FA512_MAX, Env:LLMCPU_FA512_SOFTMAX`. Leave the switches unset to use the original reductions.

The [Windows-targeted functions](results/desktop/avx512/prompt-attention/reductions/windows/both/README.md) passed 234 paired attention tests. Two [Qwen3 servers](results/desktop/avx512/prompt-attention/reductions/windows/both/serve/summary.md) also matched all 1,823,232 vocabulary scores per path on prompts of 512, 2,048 and 4,096 tokens. These checks executed the Windows instructions on Linux through the Microsoft x64 calling convention. Native Windows execution and throughput remain unmeasured.

A [5,242-token Linux command test](results/desktop/avx512/prompt-attention/reductions/command/README.md) checked the preset with and without the two switches. The normal, profiling and AVX2-only executables all answered the same question correctly. Only the first two used the AVX-512 operations.

In [18 additional Linux pairs](results/desktop/avx512/prompt-attention/reductions/both/serve/summary.md) on Qwen3 0.6B, both servers already used all three prompt optimizations above. Adding the two reductions cut total prompt processing from 186.26 to 174.09 seconds. At 4,096 tokens the median time to first token fell from 21.48 to 19.92 seconds. The two losses were at 2,048 tokens, where the result depended on test order. Both switches default to off. All 1,823,232 vocabulary scores per path matched on the tested prompts. [Clang and GCC checks](results/desktop/avx512/prompt-attention/reductions/both/clang/README.md) also cover the fallback and floating-point edge cases.

The [two matrix products](src/desktop/fa512_math.inc) widen the output vectors and keep the order of each FP32 accumulation. The default path keeps the original softmax and skips work on padding beyond the last query. The [Windows x64 object](results/desktop/avx512/prompt-attention/windows/README.md) uses the same formulas. Its [Qwen3 score checks](results/desktop/avx512/prompt-attention/windows/serve/summary.md) ran inside Linux processes using the Microsoft x64 calling convention. Windows loading and performance still need native measurement. The [native controls](results/desktop/avx512/prompt-attention/README.md) and [second compiler check](results/desktop/avx512/prompt-attention/pack/clang/README.md) cover the regular and restricted builds. The [model checks](results/desktop/avx512/attention-scores/README.md) compare 1,823,232 scores per path on Qwen3 0.6B.

The selector requires one sequence, one to four workers, at least 64 query positions, 16 or 32 query heads, eight FP16 key/value heads, 128 coordinates, the standard FP16 mask and full 64-key tiles up to 8,192 keys. It keeps the original implementation for short queries and unsupported layouts. This option applies to ordinary CPU chat and server requests. The independent JSON Lines client isolates its CPU settings from the shell. The [decode option](#long-context-qwen3-attention) below covers single-token generation.

### Long-context Qwen3 attention

For Qwen3 0.6B, rebuild the bundled runtime and try `--tuned-ops`. The preset requests prompt products and key transposition with uniform mask handling during prompt processing. For single-token decoding it requests paired AVX-512 attention, prefetch and the extended range. On Linux, try the following with the [article](results/desktop/experts.md) included in this repository.

```sh
python3 scripts/local.py qwen3-0.6b \
  'According to the introduction, what percentage of cache misses does mixed mode assign to host computation? Give the percentage only.' \
  --context-file results/desktop/experts.md --ctx 8192 --threads 3 --batch-threads 3 \
  --steps 32 --ubatch-size 256 --weights mapped --tuned-ops
```

The [article comparison](results/desktop/avx512/prompt-attention/command/summary.md) processed 5,242 input tokens per launch. The ordinary and tuned commands returned `50%` in each run. Across four pairs, median launch-to-first-byte time fell from 51.64 to 34.36 seconds. Median time to exit fell from 52.10 to 34.69 seconds. Each invocation started a fresh server. Linux could keep model pages in the file cache. The [earlier paired-attention check](results/desktop/kv-wide/four/preset/summary.md) verified the same answer on AVX2. The answer stays on standard output. Two lines on standard error report which prompt and decode operations ran. Each can fall back independently. The launcher rejects conflicting switches.

With the bundled x64 build and AVX-512 VNNI, try paired attention for a long Qwen3 0.6B Q8_0 conversation with one to four workers. Set `LLMCPU_KV512=1` to share cache reads across two query heads. Set `LLMCPU_KV512_PREFETCH=1` as well to fetch key and value rows eight positions ahead. Rebuild the bundled desktop runtime first. This Linux example uses [a document in the repository](results/desktop/row-forecast.md) and needs no model beyond the usual `qwen3-0.6b` download.

```sh
LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1 python3 scripts/local.py qwen3-0.6b \
  'In the example at the start, what are the first three input fields? Return just a comma-separated list of the three names.' \
  --context-file results/desktop/row-forecast.md --ctx 4096 --threads 3 \
  --batch-threads 3 --steps 32 --ubatch-size 256 --weights mapped
```

For paired attention alone, omit `LLMCPU_KV512_PREFETCH`. Leave both switches unset for the default. The [chat checks](results/desktop/kv-wide/chat/README.md) compared the default against pairing alone. They used masks `--mask 0x15 --batch-mask 0x15` for Linux CPUs 0, 2 and 4. Choose your own placement or let the OS decide. Both settings gave identical output bytes in all four pairs, including a response that hit its length limit.

The [two-head kernels](src/desktop/kv512_math.inc) share the FP16 key and value conversions across two queries and preserve the existing FP32 reduction order. For Qwen3 0.6B, the usual path requires a single query, 16 query heads, eight KV heads, 128 channels, an ordinary FP16 mask with key 2,049 visible, and a split cache of at most 4,096 positions including padding unless the extended range is enabled. Increasing `--ctx` alone does not trigger it. Without the shorter range described below, shorter histories keep their existing path. More than four workers, `LLMCPU_AVX512=0`, `LLMCPU_AVX512=256` and unsupported CPUs keep their existing paths. An explicit `LLMCPU_GROUPED_KV=1` selects the older grouped kernels. The independent prompts client clears these tuning options. Prefetch requires a 2,048-byte stride for both keys and values. Other eligible layouts retain ordinary paired attention. The switches require exactly `1` and are read at process startup or first use.

To try the paired kernel earlier on Qwen3 0.6B, set `LLMCPU_KV512_MID=1` alongside `LLMCPU_KV512=1`. This setting covers 1,025 to 2,048 cache columns including padding. It requires three workers, 16 query heads and a visible key at position 1,025. It does not change dispatch for larger caches. On Linux, use a UTF-8 document and leave room for the answer in the 2,048-token context.

~~~sh
LLMCPU_KV512_MID=1 python3 scripts/local.py qwen3-0.6b "Summarize the main points." \
    --context-file notes.txt --ctx 2048 --weights mapped --threads 3 --steps 32 --ubatch-size 256 --tuned-ops
~~~

The [server test](results/desktop/kv-wide/medium/summary.md) checked 34,033,664 vocabulary scores per setting and measured eight pairs per length. Both arms requested paired attention with prefetch and extended range. The second allowed an earlier start. Each request reused all but one input token. Generation covers the 31 intervals between 32 outputs. The full request includes the first token. Ratios above one favor the earlier start. These rates exclude reading a document for the first time.

| Input tokens | Generation, tokens/s | Paired rate | Faster generation | Full request ratio | Faster full request |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,025 | 26.31 → 30.67 | 1.110× | 7/8 | 1.111× | 8/8 |
| 1,537 | 24.29 → 30.45 | 1.302× | 8/8 | 1.301× | 8/8 |
| 1,793 | 21.21 → 26.76 | 1.205× | 6/8 | 1.250× | 7/8 |

To keep the paired kernel active past 4,096 keys, also set `LLMCPU_KV512_LONG=1`. It requires `LLMCPU_KV512=1`, a cache of at most 8,192 positions including padding, and visible keys at positions 2,049 and 4,097. Padding alone cannot turn it on. The [native checks](results/desktop/kv-wide/long/README.md) cover the 8,192 limit, masked holes and incompatible layouts.

In the [longer server comparison](results/desktop/kv-wide/long/serve/summary.md), both arms used paired attention and prefetch through 4,096 keys. On three workers, extending that path reduced median time for 16 warm decode steps from 987 to 749 ms at 4,097 prompt tokens and from 1,804 to 1,107 ms at 7,169. The median paired ratios were 1.28× and 1.61×. All 16 pairs favored the extension. The two paths matched all 12,914,560 checked vocabulary scores per arm. This test reused almost the entire prompt. Reading a new document can take much longer. In a separate [chat test](results/desktop/kv-wide/long/chat/README.md) on a 5,242-token article, both runs answered the question correctly and only the extended run selected paired attention.

On a Linux EPYC 9V74 guest the [mapped comparison](results/desktop/kv-wide/server/summary.md) won all 16 pairs across 2,049 and 3,585 prompt tokens. The [repacked runs](results/desktop/kv-wide/server/summary.md) won 12 of 16, with median speed ratios of 1.159× and 1.081× respectively. At 3,585 tokens with repacked weights the outcome depended on which process went first. Each timing covers 15 streamed decode steps in a warm process, starting after the first token. All timings here used Linux.

On Windows the launcher uses the same environment variables. The [Windows object checks](results/desktop/avx512/windows-paired/README.md) and [Qwen3 server comparison](results/desktop/avx512/windows-paired/serve/summary.md) ran the compiled x64 instructions on Linux using the Microsoft calling convention. Native Windows execution and performance remain unverified. In a fresh PowerShell session after rebuilding, try the [same article](results/desktop/kv-wide/long/chat/README.md) with the following command.

```powershell
.\llmcpu.ps1 qwen3-0.6b "According to the introduction, what percentage of cache misses does mixed mode assign to host computation? Give the percentage only." --context-file results/desktop/experts.md --ctx 8192 --threads 3 --batch-threads 3 --steps 32 --ubatch-size 256 --weights mapped --tuned-ops
```

Omit `--tuned-ops` in a shell without the environment switches to compare defaults.

Keep the same number of workers when checking scores. The [one-, two- and four-worker trials](results/desktop/kv-wide/workers/summary.md) forced the grouped kernel in a separate test program. It matched the default at each placement. [Changing the worker count alone](results/desktop/kv-wide/workers/compare/README.md) changed the score digest at 94 of 96 decode positions even though the winning token stayed the same. Each worker count can split and sum attention scores in a different order.

In those tests, the paired kernel finished sooner in 44 of 48 comparisons. At 2,048 and 3,584 prompt tokens the median paired speedups were 1.11× and 1.25× with one worker, 1.11× and 1.14× with two, and 1.17× and 1.18× with four. The largest gain on one worker reduced the median time per token from 128.4 to 103.0 ms. These timings cover the decode graph. Server startup and prompt processing fall outside the measurement.

The [worker comparison](results/desktop/kv-wide/spread/README.md) tested the same opt-in kernel with one to four workers. At each additional placement of one, two and four workers, the server selected the paired path when the 2,049th key became visible. All [19,447,808 scores per placement](results/desktop/kv-wide/spread/summary.md) matched the corresponding control, including cache replays. A separate short-prompt run stayed on the original path with identical scores.

In the [two-worker server timings](results/desktop/kv-wide/spread/summary.md), the next 15 tokens at a 3,585-token prompt took 890 ms with paired attention and 1,022 ms by default. The paired kernel won all eight comparisons at 1.143×. With a 2,049-token prompt the gain was smaller at 1.044× across eight pairs, with five wins. Both comparisons kept mapped weights and a warm cache.

With [one worker](results/desktop/kv-wide/spread/summary.md#warm-decode), the paired kernel won all eight pairs at each length. Median time for 15 decode steps dropped from 1,198 to 1,053 ms at 2,049 prompt tokens and from 1,980 to 1,469 ms at 3,585. The median paired speedups were 1.099× and 1.316×. These requests reuse a warm cache, so the timings exclude reading the document for the first time.

With [four workers](results/desktop/kv-wide/spread/summary.md#warm-decode), the paired kernel won five of eight rounds at 3,585 tokens with a median paired speedup of 1.153×. At 2,049 it split the rounds evenly and the faster choice depended on which arm ran first.

The [prefetch comparison](results/desktop/kv-wide/hint/serve/summary.md) started from paired attention in both arms. With three workers the 15 streamed decode steps took 513 ms with pairing alone and 423 ms with prefetch at 2,049 prompt tokens. At 3,585 they took 646 ms and 576 ms. Median paired speedups were 1.201× and 1.134×, with eight and seven wins in eight rounds respectively. With two workers prefetch won all 16 pairs, with gains of 1.084× and 1.150×. These are separate experiments on mapped weights. The [combined build](results/desktop/kv-wide/hint/integrated/summary.md) has its own command and score checks.

A [cache traversal test](results/desktop/kv-wide/stride/summary.md) took the same AVX-512 inner loops and visited all eight KV heads over 48 rows before advancing through the cache. On synthetic inputs, processing the partial attention results ran 1.05× as fast at both lengths. One CPU executed the three partitions serially. The measurement excludes the final reduction and other layers of model computation.

In the [full Qwen3 0.6B replay](results/desktop/kv-wide/traversal/summary.md), the same change matched all 5,165,824 FP32 values per arm. With three workers, it won four of twelve timing pairs at a prefix of 2,048 tokens and six of twelve at 3,584. Median paired ratios were 0.979× and 1.010×. This measures the complete single-token graph after prefill. The server keeps its existing traversal.

A [four-way comparison](results/desktop/kv-wide/look/README.md) kept the traversal fixed and tested two changes inside the AVX-512 loops. Processing adjacent keys together and prefetching eight rows ahead sped up the synthetic partial results by 1.25× at both lengths, winning 48 of 48 pairs. Against prefetch alone the combined loop gained 1.04× at both lengths. These are single-CPU kernel measurements.

With the rest of the [Qwen3 0.6B graph](results/desktop/kv-wide/look-live/summary.md#elapsed-time) included, prefetch alone reduced median time per decode step from 48.83 to 43.32 ms after 3,584 prompt tokens. Its median paired speedup was 1.136× with 23 wins in 24 rotations. At 2,048 tokens it reached 1.072× with 17 wins. Packing two keys as well improved on prefetch alone in 16 of 24 rotations at the shorter length and eight of 24 at the longer one. All four paths matched the same 5,165,824 scores per path. The measurements cover three-worker decode after prefill, excluding server overhead.

### Qwen3 4B attention

With three workers, the bundled CPU runtime can process the four queries sharing each key/value head as two consecutive pairs. This path requires 32 query heads, eight KV heads, 128 coordinates, a visible key at position 2,049 and the same AVX-512 VNNI and FP16 cache checks as Qwen3 0.6B. The normal limit for pairing on this model is 4,096 positions including padding.

For Qwen3 4B Instruct 2507 Q4_K_M, `--tuned-ops` selects mapped weights. It requests [AVX-512 prompt processing](#reading-a-long-qwen3-prompt) and paired decoding with prefetch. Each can fall back independently. Rebuild the CPU runtime and try this command from the project root.

```sh
python3 scripts/local.py qwen3-4b \
  'In the example at the start, what are the first three input fields? Return just a comma-separated list of the three names.' \
  --context-file results/desktop/row-forecast.md --ctx 4096 --threads 3 \
  --batch-threads 3 --steps 32 --ubatch-size 256 --tuned-ops
```

To compare ordinary attention, replace `--tuned-ops` with `--weights mapped` in a clean shell. To keep only the [earlier decode settings](results/desktop/kv-wide/four/launcher/summary.md), also set `LLMCPU_GROUPED_KV=0 LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1`. The preset reports prompt and decode selections on standard error. It rejects a different weight layout or a conflicting switch.

In [four paired runs](results/desktop/avx512/prompt-attention/four/command/summary.md) on Linux CPUs 0, 2 and 4, both commands used the same paired decoding and prefetch. With the prompt operations enabled, the median wait for the first answer byte fell from 68.22 to 54.75 seconds. Median time to process exit fell from 69.34 to 55.94 seconds. Both intervals include startup. The full command ran faster in 4 of four pairs, with a median paired speedup of 1.248×. Each command started a new server, read 3,264 uncached input tokens and returned `oak, ash, birch`. Linux could retain model pages in the file cache.

The [prompt score checks](results/desktop/avx512/prompt-attention/four/summary.md) compared ordinary attention with all three prompt options on 512, 2,048 and 3,584 input tokens. All 1,823,232 FP32 vocabulary scores per path matched, including the AVX2 fallback.

In the [three-way Linux server test](results/desktop/kv-wide/four/serve/summary.md), ordinary attention, pairing and pairing with prefetch matched 10,331,648 FP32 scores per path. The AVX2 fallback also matched. Pairing with prefetch reached median paired speedups of 1.206× and 1.441× over ordinary attention at 2,049 and 3,585 prompt tokens, winning all 12 matched rounds. Against pairing alone, prefetch won three of six rounds at the shorter prefix and five of six at the longer one. The interval covers 16 decode steps after the first token on a warm, reused prompt. The initial document load and prefill are outside this interval.

#### Paired Qwen3 4B decoding beyond 4,096 keys

For longer conversations with the mapped 4B file, rebuild the bundled server and try the following on Linux.

~~~sh
LLMCPU_KV512_LONG=1 python3 scripts/local.py qwen3-4b --ctx 8192 --tuned-ops \
    --weights mapped --threads 3 --batch-threads 3 --ubatch-size 256
~~~

Keep the environment setting when opening a long document or continuing a conversation. Pairing past 4,096 keys requires visible keys at positions 2,049 and 4,097. The limit of 8,192 positions includes padding. Omit `LLMCPU_KV512_LONG` to restore the normal limit on this model.

The explicit `--ubatch-size 256` reproduces the attention experiment and turns off automatic [four-row Q4_K decoding](#four-row-decoding-for-mapped-q4_k). To request both paths in ordinary chat, omit `--ubatch-size` and keep the default of 512. Look for the four-row status and the paired attention message with “extended range” on standard error. Each message reports operations actually used.

The [warm-cache comparison](results/desktop/kv-wide/quad/long/summary.md) used three workers. Each timed request reused every prompt token except the last. The times cover 16 steps after the first prediction. The complete request also includes the first token. The arrows show the two median times, first with the normal limit and then with the extension. Ratios divide those intervals within pairs. Initial processing of the long prompts and startup are outside the clocks.

| Prompt tokens | 16 steps | Paired ratio | Faster pairs | Full ratio | Faster pairs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,097 | 2.97 → 2.18 s | 1.351× | 8/8 | 1.342× | 8/8 |
| 7,169 | 4.40 → 2.81 s | 1.556× | 8/8 | 1.560× | 8/8 |

The [score check](results/desktop/kv-wide/quad/long/summary.md) compared five requests per setting. It matched all 12,914,560 FP32 scores, generated token IDs and answer text.

#### Other four-query tests

Qwen3 4B shares each cache row across four queries. For this model the [two-head comparison](results/desktop/kv-wide/summary.md) matched 7,748,736 FP32 scores per path at 517, 2,048 and 3,584 tokens. An independent llama.cpp replay matched all 7,292,928 continuation scores. A [separate AVX-512 experiment](results/desktop/kv-wide/quad/README.md) handles four queries in a single pass over those coordinates. Its [native tests](results/desktop/kv-wide/quad/summary.md) matched all 149,760 checked values per path across 36 worker chunks. These tests include padding, masked rows containing NaNs and changing softmax maxima. The dedicated four-head kernel remains experimental.

At 2,048 and 3,584 prompt tokens, the [four-head Qwen3 4B replay](results/desktop/kv-wide/quad/summary.md#integrated-score-comparisons) matched all 5,165,824 FP32 values per path. The independent b13171 reference covers 4,861,952 of those values, the 16 continuation steps at both lengths. It excludes each final prompt vector.

The [server experiment](results/desktop/kv-wide/hint/serve/README.md) isolates prefetching on top of paired AVX-512 attention. With three workers and a warm mapped model, median time for the next 15 tokens dropped from 513 to 423 ms at 2,049 prompt tokens and from 646 to 576 ms at 3,585. The median paired speedups were 1.201× with eight wins in eight pairs and 1.133× with seven wins in eight. All [19,447,808 scores per mode](results/desktop/kv-wide/hint/serve/summary.md) agreed across ordinary attention, paired attention and paired attention with prefetch. The timing excludes the initial document load and first output token.

## What the assembly changes

- [The 512-bit path](src/desktop/kquants_vl.S) reads all eight Q4_K rows with one 64-byte load. It packs two independent tokens into each ZMM accumulator. The prompt kernel applies scales every 64 terms. The single-token and routed kernels keep integer sums for all 256 terms first. The Q6_K dot combines two groups of 32 in integers before restoring the original eight FP32 lanes. All use the existing weight layouts.
- [Q4_K on AVX2](src/desktop/q4_avx2.inc) adds adjacent products in 16-bit lanes. Each partial contains at most 16 products of a four-bit weight and a signed byte. Its magnitude cannot exceed 30,720. Separate minimum and scale accumulators reproduce the two original rounding orders. Two, three or four inputs routed to the same expert can now share weight reads and scale decoding. This also applies to ordered verification of dense guesses. The special VNNI trap build keeps the upstream Q4_K control.
- [Tiled Q6_K on AVX-512](src/desktop/fold6_512.inc) transposes 16 activation rows at a time. It adds 128 to the input bytes to use unsigned-by-signed byte dots, computes one exact correction per weight block and shares it across the prompt. Each worker reuses the existing scratch space. Short or incompatible inputs keep the original driver.
- [Q6_K on AVX2 and 256-bit VNNI](src/desktop/fold6.cpp) shares 24 weight rows across four inputs at a time. Run `check-kquants --fold6` to check the results against the compiled tiled kernel. Add `--compare-fold6` to `scripts/bench_avx512.py` to [isolate Q6_K prompt speed](results/desktop/q6-tiles.md) on a local Q4_K_M file.
- [AVX-512 Q5_0 and Q8_0](src/desktop/rows_512.inc) process four or eight streams of weight rows in parallel for up to eight scattered inputs. Each half of a vector keeps the original eight partial sums for one output. If any activation contains −128, the entire group falls back before the first output store.
- Dense Q8_0 prompts can use [16 positions and three rows at a time](src/desktop/q8tile_512.inc). A worker packs up to four groups of inputs in its existing scratch space. The tile accepts widths up to 4,096 and handles complete groups of 16. Smaller groups continue through the row path. In [15 paired Qwen3 0.6B runs](results/desktop/q8-prompts.md), the median prompt speedup was 1.28× over the previous 512-bit build.
- [kquants.S](src/desktop/kquants.S) uses VEX-encoded `vpdpbusd` and `vpdpwssd`. Q4_K consumes eight rows together. The dense prompt path handles four input vectors at once. The routed path shares weight loads and decoded scales among tokens using the same expert. High nibbles stay at 16 times their value until the dot products are complete. The final arithmetic shift is exact. Separate accumulators preserve ggml's different GEMV and GEMM rounding points. For longer batches the assembly expands the Q4_K scale header once per tile into a bounded worker-local buffer. Its lane order matches the integer packing operation. The weights keep their four-bit representation on disk.
- Q6_K folds the zero point into the activation sums and shares unpacking between two or four inputs. The Q5_0 and Q8_0 prompt kernels use `w = u − z` to precompute `−z × sum(x)` for each group of four input bytes. Every row reuses the same correction. A signed −128 activation takes the original sign-handling path. A group of four or eight tokens can share each weight decode. Single-token generation uses sequential weight rows.
- The FP32 single-vector routine works on pairs of rows. At width 64 it keeps the entire input in eight YMM registers across the row loop.
- The BF16 assembly expands a small group of input vectors once for multiple rows. Weights stay in BF16. The single-input kernel keeps four partial sums per output. The prompt kernel processes four rows and up to three independent inputs together.
- The AVX2 packers transpose Q4_K and MXFP4 bytes directly. The [loader](src/desktop/weights.cpp) divides large tensors among up to eight workers and respects the process CPU affinity on Linux. The MXFP4 path extracts eight exponent bytes and interleaves the two halves of each 16-byte payload. Existing pack files use the same format. [Routing](src/desktop/route_tasks.inc) divides the output neurons into independent tasks without changing top-k selection.
- The greedy sampler uses an AVX2 pass to find a maximum, then checks for ties and NaNs. Grammar-constrained and non-greedy requests, ineligible sampling options and ambiguous winners use the full sampler. The verification command below runs both on the same inputs.
- For large BPE vocabularies, the loader builds merge ranks alongside the token dictionary. Each merge keeps its two halves in one string. Four workers populate disjoint sections of the decoded token table.
- [Gated delta attention](src/desktop/delta.cpp) splits a 128-wide state into strips of 32 rows for longer inputs. The hot state in a strip is 16 KiB. An AVX2 and FMA loop reads the preceding state during the update, avoiding a separate copy. Short speculative rollbacks replay only the committed part of the state. Tests compare both the attention output and the recurrent state.
- Qwen4 residual injection uses separate AVX2 multiply and add instructions to preserve rounding. Wide elementwise operations can split a single long row across workers. Inkling uses this for its large activation vectors.
- The CMake integration checks the dependency revision and makes private source copies under `build\`. The original AVX2 implementations are linked into the same executable. `--backend stock` selects those implementations and the original loader. It is the CPU reference for the parity tests.
- For independent requests the client disables reusable prompt checkpoints and the server's RAM prompt cache. Independent Inkling 2 and Qwen3.8 requests and simultaneous launches of known prepared targets can skip the server's two-token rollback probe while retaining full rollback. The [guarded KV cache check](results/desktop/cpu-startup.md) also skips that graph for mapped or prepared Qwen2, Qwen3, Granite MoE and GPT-OSS models, and for the Qwen3 0.6B package. These caches retain partial rollback. Speculation, ordinary interactive chat and document checkpoints keep the standard probe. Set `LLMCPU_STARTUP_PROBE=1` to force the original check.

## Reproduction

The [i9-13900K](https://www.intel.com/content/www/us/en/products/sku/230496/intel-core-i913900k-processor-36m-cache-up-to-5-80-ghz/specifications.html) has no general-purpose NPU for these models. Its [GNA](https://edc.intel.com/content/www/us/en/design/products/platforms/details/raptor-lake-s/13th-generation-core-processors-datasheet-volume-1-of-2/004/intel-gmm-and-neural-network-accelerator/) handles specialized workloads. Windows exposed only the RTX 4090 as a display adapter during the tests. The UHD 770 integrated GPU [shares system memory](https://www.intel.com/content/www/us/en/support/articles/000020962/graphics.html), so a second device would contend for the same bandwidth during generation. No firmware changes or iGPU offload are required.

The optional CUDA reference uses the [Windows CUDA 13.5 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) with a compatible installed NVIDIA driver. Its DLLs remain in `.deps\cuda-b13171\`. No driver installation is performed. The test requests all layers on CUDA and checks the reported offload count. Lazy embedding tables may remain host-mapped.

```powershell
& $py scripts\fetch_desktop.py qwen38 cuda
& $py scripts\prepare_weights.py qwen38
& $py tests\test_desktop.py
& $py scripts\check_desktop.py qwen4 inkling2 qwen38 --out local-runs\logits-new
& $py scripts\check_desktop.py qwen4 inkling2 qwen38 --check-greedy 96 --out local-runs\logits-new
& $py scripts\report_checks.py local-runs\logits-new --out local-runs\checks-new.md
& $py scripts\check_lossless.py inkling2 qwen4 --out local-runs\lossless-new
& $py scripts\check_lossless.py inkling2 qwen4 --out local-runs\lossless-new --report local-runs\lossless-new.md
& $py scripts\bench_layouts.py inkling2 qwen4 --rounds 8 --out local-runs\layouts-new
& $py scripts\bench_layouts.py inkling2 qwen4 --out local-runs\layouts-new --report local-runs\layouts-new.md
& $py scripts\check_lossless.py qwen4 --dense --out local-runs\extra-checks
& $py scripts\check_lossless.py inkling2 --q5 --out local-runs\extra-checks
& $py scripts\check_lossless.py inkling2 qwen4 --out local-runs\extra-checks --report local-runs\extra-checks.md
& $py scripts\bench_layouts.py qwen4 --dense --rounds 8 --out local-runs\layouts-extra
& $py scripts\bench_layouts.py inkling2 --q5 --rounds 8 --out local-runs\layouts-extra
& $py scripts\bench_layouts.py inkling2 qwen4 --out local-runs\layouts-extra --report local-runs\layouts-extra.md
& $py scripts\check_lossless.py qwen38 --out local-runs\fold-checks
& $py scripts\check_lossless.py qwen38 --out local-runs\fold-checks --report local-runs\fold-checks.md
& $py scripts\bench_layouts.py qwen38 --rounds 6 --out local-runs\fold-timing
& $py scripts\bench_layouts.py qwen38 --out local-runs\fold-timing --report local-runs\fold-timing.md
& $py scripts\check_lossless.py inkling2 --routed --out local-runs\routed-checks
& $py scripts\bench_layouts.py inkling2 --routed --inputs 32 128 512 --outputs 16 64 --rounds 8 --out local-runs\routed-timing
& $py scripts\check_lossless.py qwen4 --diagonal --out local-runs\diagonal-checks
& $py scripts\check_lossless.py inkling2 --diagonal --prefixes 128 248 509 --out local-runs\diagonal-checks
& $py scripts\bench_layouts.py qwen4 --diagonal --inputs 32 256 1024 --outputs 8 32 --rounds 8 --out local-runs\diagonal-timing
& $py scripts\bench_layouts.py inkling2 --diagonal --inputs 128 512 --outputs 8 32 --rounds 8 --out local-runs\diagonal-timing

& $py scripts\check_lossless.py qwen38 --tiles both --out local-runs\tile-checks
& $py scripts\bench_layouts.py qwen38 --tiles both --rounds 6 --out local-runs\tile-timing
& $py scripts\bench_layouts.py qwen38 --out local-runs\tile-timing --report local-runs\tile-timing.md
& $py scripts\bench_tiles.py q4 --plans 32x96x2 64x96x2 64x64x0 64x256x2 --tokens 32 128 512 --rounds 4 --repeats 9 --out local-runs\tiles-prompt.jsonl
& $py scripts\bench_tiles.py q4 --plans 32x96x2 64x96x2 64x64x0 --tokens 1 3 8 16 --rounds 4 --repeats 21 --mask 0x5555 --out local-runs\tiles-decode.jsonl
& $py scripts\bench_tiles.py q6 --plans 96x256x2 96x256x0 24x128x0 --tokens 32 128 512 --rounds 4 --repeats 9 --out local-runs\tiles-six.jsonl
& $py scripts\bench_tiles.py q8 --plans 32x32x2 64x32x2 64x64x2 128x64x2 64x16x1 32x32x0 --tokens 8 32 128 --rounds 4 --repeats 11 --mask 0x5555 --out local-runs\tiles-q8-small.jsonl
& $py scripts\bench_tiles.py q8 --plans 32x32x2 64x32x2 64x64x2 128x64x2 64x16x1 32x32x0 --tokens 192 256 512 --rounds 4 --repeats 7 --mask 0xffff5555 --out local-runs\tiles-q8-big.jsonl

& $py scripts\bench_tiles.py --report local-runs\tiles-prompt.jsonl local-runs\tiles-decode.jsonl local-runs\tiles-six.jsonl --out local-runs\tiles.md
& $py scripts\check_lossless.py inkling2 qwen4 --combined --out local-runs\paired-checks
& $py scripts\check_lossless.py inkling2 qwen4 --out local-runs\paired-checks --report local-runs\paired-checks.md
& $py scripts\bench_layouts.py inkling2 qwen4 --combined --rounds 8 --out local-runs\paired-timing
& $py scripts\bench_layouts.py inkling2 qwen4 --out local-runs\paired-timing --report local-runs\paired-timing.md
& $py scripts\cpu_cache.py
.\build\desktop\bin\check-kquants.exe --cache 0x4 131072
.\build\desktop\bin\check-kquants.exe --kernel-cache 0x5555 131072
foreach ($mask in '0x4','0x10000') {
    .\build\desktop\bin\check-kquants.exe --bench-records $mask > "local-runs\records-$mask.json"
    .\build\desktop\bin\check-kquants.exe --bench-panels $mask > "local-runs\panels-$mask.json"
}
.\build\desktop\bin\check-kquants.exe --bench
.\build\desktop\bin\check-kquants.exe --bandwidth 0x5555 2048
& $py scripts\bench_desktop.py inkling2 qwen4 qwen38 --engines stock stock-tuned cpu cuda --copy --out local-runs\matrix-new
& $py scripts\report_desktop.py local-runs\matrix-new --engines stock-tuned cpu cuda stock --target 1000 --out local-runs\matrix-new.md
& $py scripts\bench_desktop.py inkling2 qwen4 qwen38 --engines cpu cuda --inputs 4096 --outputs 512 --ctx 8192 --out local-runs\long-new
& $py scripts\report_desktop.py local-runs\long-new --engines cpu cuda --target 1000 --out local-runs\long-new.md
& $py scripts\bench_desktop.py inkling2 qwen4 qwen38 --engines cpu cpu-suffix cpu-edit cpu-splice cpu-auto cpu-hybrid cuda --inputs 32 --outputs 48 --copy --edit --series --out local-runs\suffix-new
& $py scripts\report_desktop.py local-runs\suffix-new --engines cpu cpu-suffix cpu-edit cpu-splice cpu-auto cpu-hybrid cuda --out local-runs\suffix-new.md
& $py scripts\bench_rewrite.py qwen4 inkling2 qwen38 --out local-runs\rewrite-new
& $py scripts\bench_rewrite.py qwen4 inkling2 qwen38 --out local-runs\rewrite-new --report local-runs\rewrite-new.md
& $py scripts\check_verification.py qwen4 inkling2 qwen38 --out local-runs\verification-new
& $py scripts\bench_verification.py qwen4 inkling2 qwen38 --out local-runs\pools-verify-new
& $py scripts\bench_verification.py qwen4 inkling2 qwen38 --out local-runs\pools-verify-new --report local-runs\pools-verify-new.md
& $py scripts\check_screen.py qwen4 inkling2 qwen38 --out local-runs\screen-new
& $py scripts\check_screen.py qwen4 inkling2 --bits 3 --subspace --out local-runs\screen-subspace-new

& $py scripts\check_screen.py qwen4 inkling2 --bits 3 --fit --sign --out local-runs\screen-sign-new
& $py scripts\check_screen.py qwen4 inkling2 --bits 3 --fit --splice --inputs copy edit series --out local-runs\screen-splice-new
& $py scripts\bench_projection.py qwen4 qwen38 --ranks -2 --check --out local-runs\recent-new
& $py scripts\bench_grammar.py qwen4 inkling2 qwen38 --rounds 4 --cuda --out local-runs\grammar-new
& $py scripts\check_verification.py qwen4 inkling2 qwen38 --grouped-kv --out local-runs\verify-kv-new

& $py scripts\check_screen.py qwen4 inkling2 --bits 3 --out local-runs\screen-new-3
& $py scripts\bench_desktop.py qwen4 inkling2 --engines cpu cpu-screen cpu-screen3 --inputs 32 512 --outputs 16 128 --trials 5 --out local-runs\screen-timing-new
& $py scripts\bench_cache.py qwen4 inkling2 --pools --inputs 64 96 128 160 192 256 --outputs 4 --trials 2 --out local-runs\pools-new.jsonl
& $py scripts\bench_cache.py qwen4 inkling2 --inputs 512 --outputs 8 --out local-runs\strips-new.jsonl
& $py scripts\bench_startup.py qwen4 inkling2 qwen38 --engines stock cpu-repack cpu-adaptive cpu-mapped cpu-stream-gguf cuda --out local-runs\scenarios-new\startup.jsonl
& $py scripts\bench_startup.py qwen4 inkling2 qwen38 --command --engines cpu-adaptive cuda --out local-runs\scenarios-new\command.jsonl
& $py scripts\bench_answers.py qwen4 inkling2 qwen38 --out local-runs\scenarios-new\answers
& $py scripts\bench_answers.py qwen4 inkling2 qwen38 --structured --out local-runs\scenarios-new\answers
& $py scripts\bench_answers.py inkling2 --answer-only --engines cpu cuda --out local-runs\scenarios-new\answers
& $py scripts\bench_answers.py inkling2 --engines cpu cuda --extended --out local-runs\answers-extended
& $py scripts\bench_answers.py inkling2 --engines cpu cuda --extended --answer-only --out local-runs\answers-extended
& $py scripts\report_quality.py local-runs\answers-extended --models inkling2 --engines cpu cuda --compare-answer-only --out local-runs\answer-time.md
& $py scripts\bench_document.py qwen4 inkling2 qwen38 --out local-runs\scenarios-new\document
& $py scripts\bench_switch.py --modes cpu cuda split --out local-runs\scenarios-new\switch
& $py scripts\report_scenarios.py local-runs\scenarios-new --out local-runs\scenarios-new.md
```

Run timings serially on an otherwise idle machine. The `stock-tuned` comparison keeps the original CPU kernels but uses the same worker pools and crossover as `cpu`. This isolates the effect of the scheduling choices. The matrix uses three independent requests per cell, 32 and 1,024 input tokens crossed with 16 and 256 output tokens, plus an optional copy task. Input counts are tokenizer-specific. Setup verifies the token round trip. The timed request sends text so it includes tokenization. Prompt reuse is disabled. Fixed-length raw completions ignore EOS, validate both token counts and keep SHA-256 hashes of output IDs. Raw token budgets measure speed, with separate chat tests for correct natural answers. `bench_rewrite.py` checks the entire answer at its natural stop. It compares the syntax tree of each Python program without executing the generated code and checks every line of the text tasks. A single outer code fence is accepted.

`check_desktop.py` compares all FP32 output scores at 456 positions per model across stock, fixed-worker optimized and tuned CPU runs. It also hashes the full tokenizer tables and ranked merges. Pass `--vocab-only` to run the tokenizer test without loading model weights. The tests cover the direct CPU fast paths. Different floating-point evaluation orders in CUDA, unprepared layouts or speculative verification can yield different output.

The switch benchmark issues nine independent questions, three per model. It compares three CPU servers held open, one fully offloaded CUDA model at a time, and an optional partial GPU allocation for three servers. The split configuration is sized for this 24 GiB card. Avoid that mode on a smaller or busy GPU.

The client times first token arrival, first nonblank text, gaps between token deliveries and completion of the entire stream. Tokens bundled in one event have zero intervening delay. A large verification block can leave a long pause even when the 95th percentile is zero. New reports include the median of each request’s longest gap. The rewrite benchmark measures gaps between nonempty chat chunks, which can each contain several tokens. Chat time to first output can include a reasoning delta. Time to first visible text excludes reasoning. Process measurements start immediately before server setup and end after the answer stream, excluding client interpreter startup, weight preparation and server teardown. A fresh process can still read pages from the operating system file cache.

The separate `--command` trial includes Python startup, model discovery and the time until the answer reaches standard output. It reports process exit separately. Windows [working set and fault counts](https://learn.microsoft.com/en-us/windows/win32/memory/working-set) include shared pages and soft faults. A fault can be resolved from RAM.

For an isolated first-read test, `bench_startup.py --fresh-pack` creates a temporary copy with [unbuffered Windows file I/O](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-copyfileexw) before each timed launch. Specify only prepared CPU engines, for example `qwen4 --engines cpu-adaptive cpu-packed --trials 1 --fresh-pack`. This writes an entire pack per trial and requires free SSD space. It leaves the global file cache, original GGUF and drive controller cache alone.

For a first-read comparison between CPU and CUDA, `--fresh-gguf` makes a private unbuffered copy of each GGUF shard and any required CPU pack. Copying happens before timing. The following test writes about 161 GiB of temporary files in total. Temporary files are removed when each server exits. This optional test never runs during normal use.

```powershell
& $py scripts\bench_startup.py qwen4 inkling2 qwen38 --engines cpu-adaptive cuda --fresh-gguf --trials 1 --out local-runs\scenarios-new\storage.jsonl
```

For operator-level profiling, run two passes. The second pass captures the matrix sizes and selected expert IDs. The report checks matching input and output hashes before comparing the traces.

```powershell
.\scripts\build_desktop.ps1 -Offline -Profile
& $py scripts\profile_desktop.py qwen4 inkling2 qwen38 --inputs 256 --outputs 64 --out local-runs\profile-new
& $py scripts\profile_desktop.py qwen4 inkling2 qwen38 --inputs 256 --outputs 64 --matrices --out local-runs\profile-new\matrices
& $py scripts\profile_desktop.py qwen4 inkling2 qwen38 --inputs 256 --outputs 64 --zeros --out local-runs\profile-new\zeros
& $py scripts\report_profile.py local-runs\profile-new --out local-runs\profile-new.md
.\scripts\build_desktop.ps1 -Offline
```

The last command restores the normal configuration. The profiler counts logical matrix operand bytes and elapsed operation time including thread synchronization. Hardware memory traffic can differ because of cache hits, other transfers and repeated reads.

### Smaller GGUFs

After building the desktop runtime, try one of these models. The [fetcher](scripts/fetch_desktop.py) downloads just the requested GGUF from a pinned Hugging Face revision, verifies the byte count and SHA-256 and prints a chat command. A matching local LM Studio file can be checked in place. Only this download step needs network access. The short names below use ordinary CPU settings. Use the full path if you have multiple copies of a file.

| Name | Model | GGUF size | Weight format |
|---|---|---:|---|
| `smollm2-135m` | [SmolLM2 135M Instruct](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | 101 MiB | Q4_K_M |
| `smollm2-135m-q4-0` | [SmolLM2 135M Instruct](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) | 88 MiB | Q4_0 |
| `danube3-0.5b` | [H2O Danube3 500M Chat](https://huggingface.co/h2oai/h2o-danube3-500m-chat-GGUF) | 303 MiB | Q4_K_M |
| `danube3-0.5b-q5` | [H2O Danube3 500M Chat](https://huggingface.co/h2oai/h2o-danube3-500m-chat-GGUF) | 351 MiB | Q5_K_M |
| `qwen3-0.6b` | [Qwen3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) | 610 MiB | Q8_0 |
| `granite-moe` | [Granite 3.0 1B A400M Instruct](https://huggingface.co/bartowski/granite-3.0-1b-a400m-instruct-GGUF) | 784 MiB | Q4_K_M |
| `qwen2.5-1.5b` | [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | 1,066 MiB | Q4_K_M |
| `qwen2.5-1.5b-q4-0` | [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | 1,017 MiB | Q4_0 |
| `qwen2.5-1.5b-q5` | [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | 1,226 MiB | Q5_K_M |
| `qwen3-4b` | [Qwen3 4B Instruct 2507](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) | 2,382 MiB | Q4_K_M |

SmolLM2 and Danube3 use the Llama architecture. The SmolLM2 downloads are community quantizations with a hidden width of 576. The Q4_K_M file contains 166 Q5_0 matrices. Both Danube3 files contain 17 Q6_K matrices. The other 97 matrices use Q4_K or Q5_K according to the selected file. For a short chat on a machine with limited RAM, try loading the GGUF directly.

```sh
python3 scripts/fetch_desktop.py danube3-0.5b
python3 scripts/local.py danube3-0.5b "What is the capital of France?" --ctx 1024 --steps 32 --weights mapped
```

The Qwen2.5 aliases use files from the publisher. The `qwen2.5-1.5b-q5` file contains 169 Q5_K and 29 Q6_K matrices. The optional grammar shortcuts for Qwen2.5 use `qwen2.5-1.5b`. Earlier [AVX-512 tests](results/desktop/avx512.md) used a locally quantized 1.5B file with shared embedding and output weights. Check the file digest when reproducing a result.

The smaller Q4_0 files use different output layers. [SmolLM2](results/desktop/mapped-q40/initial-smollm2-135m-q4-0.json) contains 207 Q4_0, three Q4_1 and one Q8_0 matrix. [Qwen2.5](results/desktop/mapped-q40/initial-qwen2.5-1.5b-q4-0.json) contains 197 Q4_0 matrices and a Q6_K output matrix. Each link includes a mapped score baseline against llama.cpp b13171 for that specific file. Different quantizations can give different answers.

**Speed up long Q4_0 prompt rows.** On a CPU with AVX-512 VNNI, the bundled runtime splits the 8,960-input, 1,536-output projection of mapped `qwen2.5-1.5b-q4-0` into pieces that fit the existing worker buffer. Each piece resumes the same accumulators. The split path needs at least 16 prompt tokens in the matrix call. Set `LLMCPU_Q40_LARGE=0` to compare against the previous kernel. In the [warm-server experiment](results/desktop/q40-split/server/README.md), first-token speed improved by 1.104× and 1.084× at 128 and 256 input tokens. A short control also moved, so we cannot attribute the change in total response time to the kernel.

**Try two streams for Q4_K generation.** On repacked weights, set `LLMCPU_Q4_REPACK_GEMV=1` for a single invocation of `scripts/local.py` to share each input across two strips of eight output rows. This needs AVX-512 VNNI. It uses the same weight file. The [generation benchmark](results/desktop/repacked-q4/README.md#full-model-checks) measured 1.113× on Qwen2.5 1.5B and 0.997× on Qwen3 4B. The option is off by default. The JSON Lines client keeps its own kernel settings.

```sh
# Run in Bash. Omit the environment setting for the control.
LLMCPU_Q4_REPACK_GEMV=1 python3 scripts/local.py qwen2.5-1.5b "What does a CPU cache do?" --weights repack --steps 64
```

The [combined Linux build](results/desktop/repacked-q4/rebuild/README.md) reproduced the earlier full-score checks on all three GGUFs. Test each file against its own weight layout.

We checked every vocabulary score at 456 positions against an independent llama.cpp b13171 build. The initial checks cover Danube3 Q5_K_M with [mapped](results/desktop/mapped-q5/initial-danube3-0.5b-q5.json) and [repacked](results/desktop/mapped-q5/initial-repack-danube3-0.5b-q5.json) settings and Qwen2.5 Q5_K_M with [mapped](results/desktop/mapped-q5/initial-qwen2.5-1.5b-q5.json) and [repacked](results/desktop/mapped-q5/initial-repack-qwen2.5-1.5b-q5.json) settings. Enabling repacking only affects tensor types supported by the CPU repacker.

```sh
python3 scripts/fetch_desktop.py qwen3-4b
python3 scripts/local.py qwen3-4b "Explain CPU caches in two sentences." --steps 96
```

Running a model also requires memory for the runtime, working buffers and KV cache. Reduce `--ctx` for short requests on machines with limited RAM.

### Check Granite on your CPU

For `granite-moe` with two, three or four workers, [compare the two schedules](results/desktop/granite-routing/confirm/README.md) on an idle machine. Build the current bundled server and download the GGUF first. Use the worker count and weight layout you plan to run.

```sh
python3 scripts/confirm_granite.py --threads 3 --weights mapped --out local-runs/granite-check.json
```

The check verifies that the server used the expected AVX-512 VNNI kernels and that all delivered IDs and text matched. It starts six pairs of servers by default. Each pair measures warm requests with 32, 128 and 509 input tokens and 32 output tokens. Use `--steps 64` for longer replies or `--rounds 1` for a compatibility check. For repacked weights, use `--weights repack` and a fresh output file. On Windows use `python` in place of `python3`.

The script prints launch commands only when the benefit exceeds run-to-run variation, both launch orders improve and no measured phase or prompt crosses the [slowdown threshold](results/desktop/granite-routing/confirm/README.md#what-counts). Startup is excluded. The optional JSON file contains hashes and measurements. The check leaves the default schedule unchanged.

### Granite on two AVX-512 workers

If you have two workers to spare, try assigning four of Granite's eight selected experts to each worker. On an AVX-512 VNNI CPU the bundled runtime can do this for one generated token at a time. Compare the same prompt, worker count and weight layout with and without `LLMCPU_GRANITE_ROWS=1`.

```sh
python3 scripts/local.py granite-moe "What is a CPU cache?" --threads 2 --ctx 2048 --steps 32 --weights mapped
LLMCPU_GRANITE_ROWS=1 python3 scripts/local.py granite-moe "What is a CPU cache?" --threads 2 --ctx 2048 --steps 32 --weights mapped
```

In [eight pairs of five requests](results/desktop/granite-routing/two/model/summary.md), mapped weights gave a median 1.086× speedup for all five requests together and 1.199× for the work after the first tokens. Both intervals improved in all eight pairs. The first token on a fresh server took longer, with the median rising from 133 to 148 ms. With repacked weights the five-request ratio was 1.072×, and the 128-token prompt was close to even. This is a comparison at **fixed worker count**. The [measurement protocol](results/desktop/granite-routing/two/model/README.md) covers thread placement and output checks.

### Granite on three AVX-512 workers

For `granite-moe`, try dividing the eight selected experts' rows among three workers. This can speed up single-token generation on an AVX-512 VNNI CPU. Build the current bundled server and use the same weight layout for both commands. On Linux, run them from the repository root.

```sh
python3 scripts/local.py granite-moe "What is a CPU cache?" --threads 3 --ctx 2048 --steps 32 --weights mapped
LLMCPU_GRANITE_ROWS=1 python3 scripts/local.py granite-moe "What is a CPU cache?" --threads 3 --ctx 2048 --steps 32 --weights mapped
```

For repacked weights, change both invocations to `--weights repack`. Changing the layout itself can change the answer. The environment setting is optional. It only affects eligible single-token Q4_K and Q6_K expert products with two, three or four workers. The bundled CPU launcher selects the optimized backend. Other thread counts, AVX2-only machines and larger batches keep their usual schedules.

On the Linux test machine, [warm requests](results/desktop/granite-routing/model/summary.md) were 1.080–1.107× as fast with mapped weights and 1.040–1.057× as fast with repacked weights, using the median of eight paired ratios per workload. On mapped weights after 128 input tokens, the time to generate the 31 tokens following the first fell from a median 469 to 390 ms. That interval improved in all eight pairs. The first token of a fresh request took slightly longer in the median on both layouts. See the [method and caveats](results/desktop/granite-routing/model/README.md).

### Granite on four AVX-512 workers

With four workers the same option assigns two whole experts to each worker. Try it with mapped weights and a short prompt followed by a longer reply. Compare the same worker count, model and layout with and without the variable. The worker count itself can affect the answer.

```sh
python3 scripts/local.py granite-moe "What is a CPU cache?" --threads 4 --ctx 2048 --steps 32 --weights mapped
LLMCPU_GRANITE_ROWS=1 python3 scripts/local.py granite-moe "What is a CPU cache?" --threads 4 --ctx 2048 --steps 32 --weights mapped
```

On a [five-request mix](results/desktop/granite-routing/four/model/README.md) with mapped weights the two eight-pair series measured 1.073× and 1.045× for whole requests. After the first token, generation improved in 7 of 8 pairs in each series. Results were [less consistent for repacked weights](results/desktop/granite-routing/four/model/replication/summary.md). In particular, the 128-token prompt with a 32-token reply ran slower in both series. Leave the option off for that workload.

### Use a smaller local model for proposals

For one greedy CPU request, `--draft-model PATH` lets a smaller Qwen3 propose the next token. The target checks every proposal and supplies its own token on a miss. Matching Qwen2 pairs can also use this experimental path. The server checks both tokenizers and requires two models in the same family. Loading a second model and processing the prompt twice can outweigh savings on short answers.

Use an existing compatible GGUF, or prepare a smaller draft separately. This example assumes the two Qwen3 files above are already local and the Linux build is configured. Requantization is lossy and can reduce draft acceptance. Choose a fresh output filename and keep the original target unchanged.

```sh
cmake --build build/linux --target llama-quantize
build/linux/bin/llama-quantize --allow-requantize models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf models/qwen3-0.6b/draft-Q4_K_M.gguf Q4_K_M 3
python3 scripts/local.py qwen3-4b "Write a Python merge of two sorted iterators." --draft-model models/qwen3-0.6b/draft-Q4_K_M.gguf
```

The launcher never downloads or converts weights. Both models use the same `--threads` and `--mask`. This mode defaults to `--weights repack` and `--draft-tokens 1`. Try `--weights mapped` or a cap of 1–15. To compare with direct generation, use `--bench 3` on both commands with identical prompts, threads, context and weight mode. Check each trial's output IDs, wall time and `timings.draft_n_accepted` against `timings.draft_n`. Omit `--draft-model` for the direct run.

**One-token drafts on AVX-512 VNNI.** For the Qwen3 4B target and the 0.6B Q4_K_M draft above, request four rows at a time for single inputs and split weight streams for two inputs. These switches apply to both models. On Linux, try a chat prompt after rebuilding the server.

~~~sh
LLMCPU_Q4_GEMV4=1 LLMCPU_Q4_TWO=split \
    python3 scripts/local.py qwen3-4b "Write a Python merge of two sorted iterators." \
    --draft-model models/qwen3-0.6b/draft-Q4_K_M.gguf --draft-tokens 1 \
    --weights mapped --threads 3 --ctx 2048 --steps 48
~~~

Omit `LLMCPU_Q4_TWO` to try the same draft with ordinary verification. Also omit both draft arguments to generate directly with the four-row path.

The [eight-round comparison](results/desktop/draft-model/two/summary.md) used raw continuations on a running server. It covered database advice, a Python function and a repeated passage with 48 outputs each. Each time below is the median sum in seconds across those three requests. Generation runs from first to last token. Completion includes prompt processing through stream closure. Loading both models can add time to a fresh command.

| Setting | Wait for first tokens | Generation | Completion | Generation tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Direct | 2.13 | 14.52 | 16.66 | 9.71 |
| Direct with four rows | 2.15 | 13.27 | 15.41 | 10.62 |
| Four rows and draft | 2.43 | 11.78 | 13.99 | 11.97 |
| Four rows, draft and split verification | 2.34 | 10.68 | 13.07 | 13.20 |

The last setting beat direct four-row generation in seven of eight rounds. The median paired generation speedup was 1.24× overall, 1.05× on advice, 1.41× on code and 1.32× on copying. Changing only the verification kernel improved generation in all eight rounds, by a median 1.054×. All four settings matched on [target scores and token IDs](results/desktop/draft-model/two/summary.md#target-verification). The [acceptance counts](results/desktop/draft-model/README.md#how-much-can-one-neural-proposal-cost) help explain when a separate draft can repay its cost.

In [four new chats with natural stops](results/desktop/draft-model/two/paired/chat/summary.md), the same one-token draft and split verification beat direct four-row generation in 11 of 12 rounds. The median paired speedup was 1.125× during generation and 1.081× including the first token. The four first-token waits added up to a median 3.92 seconds with the draft and 3.71 seconds without. Each round delivered 223 tokens. All four answers matched the direct model, including its Markdown fence on a code-only request.

The [experimental cache change](results/desktop/draft-model/two/paired/chat/summary.md#follow-up-decision) in that comparison combined 90 updates per round. It won nine of twelve generation pairs against the existing draft but its 1.028× median fell short of the 1.03× threshold. The example above uses the existing draft.

**Choosing a proposal limit.** In [eight rounds on the same four chats](results/desktop/draft-model/two/widths/summary.md), adding `LLMCPU_Q4_FOUR=1` and changing `--draft-tokens 1` to `--draft-tokens 3` improved generation by a median 1.265× on the JSON task. On prose advice the ratio was 0.858×. The combined ratio was 1.027× with five wins in eight pairs. Keep one guess for mixed work. The [per-chat counts](results/desktop/draft-model/README.md#choosing-between-one-and-three-guesses) show when a longer prediction saves enough target calls to pay for the extra guesses. In [four new chats](results/desktop/draft-model/README.md#adapting-the-number-of-guesses), switching between one and three guesses during an answer beat a fixed one-guess draft in only four of eight rounds.

**Rebuild the server if you use more than one proposal.** An earlier version could reject a valid stop when both models chose the same end token before the last proposal. The [early-stop check](results/desktop/draft-model/early-stop/summary.md) compares direct generation with draft limits of one, two and four. The target was Qwen3 4B and the draft was the original Qwen3 0.6B Q8_0 file. You can try that pair with the files from `scripts/fetch_desktop.py`.

~~~sh
python3 scripts/local.py qwen3-4b "What is the capital of France? Answer in one short sentence." \
    --draft-model models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf --draft-tokens 4 \
    --weights mapped --ctx 2048 --threads 3 --steps 16
~~~

Both CPU paths reproduced their direct answers and all vocabulary scores for the delivered tokens. The table counts six requests per setting, including a repeated arithmetic question to check the draft cache. The last two columns count cases where a matching end token stopped verification early.

| CPU path | Delivered tokens | Scores per setting | Two proposals | Four proposals |
| --- | ---: | ---: | ---: | ---: |
| AVX-512 VNNI | 46 | 6,989,056 | 1 | 1 |
| AVX2 | 46 | 6,989,056 | 1 | 1 |

The [paired benchmark](scripts/bench_draft_model.py) rotates launch order, checks the delivered IDs against direct generation and verifies how much of the draft cache survived each rejection. It repeats a short request at the end to check that unrelated prompts left no stale draft decisions. Reported request times exclude model loading.

```sh
python3 scripts/bench_draft_model.py qwen3-4b \
    --draft-model models/qwen3-0.6b/draft-Q4_K_M.gguf --rounds 6 --steps 64 \
    --out local-runs/qwen3-draft.json
```

### GPT-OSS 20B

The [GPT-OSS 20B GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF) is a single **11.28 GiB** download. Use the original MXFP4 file directly for lower startup memory use. This example ran on a 16 GiB Linux VM using three CPU workers.

```sh
python3 scripts/fetch_desktop.py gpt-oss-20b
python3 scripts/local.py gpt-oss-20b "What is the capital of France? Respond with the city name only." --weights mapped --ctx 2048 --steps 128 --threads 3
```

The [AVX-512 results](results/desktop/mxfp4.md) include all 456 vocabulary vectors and a comparison with native llama.cpp. The mapped mode reads [row-major MXFP4](src/desktop/mxrows_512.inc) from the GGUF. The default `repack` mode uses an [eight-row layout](src/desktop/mxfp4_512.inc) and allocates about 9.5 GiB for repacked tensors at startup. The GGUF can stay on disk in both modes. Compare scores within the same layout. Models with private reasoning may consume several tokens before the first visible text.

For independent questions, see [GPT-OSS queues](#gpt-oss-queues) for shared documents, the [pickup example](examples/gpt-oss-fact.jsonl) and how to handle incomplete answers.

Run `check-kquants --mxgraph` to test real expert graphs including skipped slots, different numbers of input slots, per-channel scales and worker splits. On AVX-512 VNNI, the mapped kernels share each expert's active inputs across 128 output rows at a time for batches of 32 or more tokens. Shorter batches still use ggml scheduling. Set `LLMCPU_MX_STRIP=0` to disable this or use a multiple of four from 16 up to force a strip size on all batch lengths. See the [scheduling sweep](results/desktop/mxfp4.md#assigning-mapped-rows-to-workers).

#### Sharing expert weights across prompt positions

With a long document on AVX-512 VNNI, try `LLMCPU_MX_TRIPLE=1` after rebuilding. For example, use a UTF-8 document that fits inside the context with room for your question, the chat template and the answer. Remove the environment setting to compare.

~~~sh
LLMCPU_MX_TRIPLE=1 python3 scripts/local.py gpt-oss-20b "Summarize the key decisions." \
    --context-file notes.txt --weights mapped --ctx 2048 --ubatch-size 512 --threads 3 --steps 128
~~~

An expert can receive many positions from one prompt. For strips of 64 or 128 rows with at least 32 positions assigned to that expert, the [assembly](src/desktop/mxtriple_512.inc) shares three decoded rows across sixteen inputs. The kernel needs 107,640 bytes of the existing per-worker buffer. Partial groups keep the previous path. The setting leaves single-token generation unchanged. See [why the threshold is 32](results/desktop/mxfp4-panel/triple/groups/summary.md).

The [model trial](results/desktop/mxfp4-panel/triple/prompt/summary.md) used fixed input IDs, three Linux workers and eight generated tokens per request. Times exclude server startup and tokenization. Each request processed its entire prompt. The table compares the original setting with the new kernel. Ratios above one favor sharing the weights.

| Prompt tokens | Prompt tokens/s | Paired prompt ratio | Prompt wins | First token | Full request ratio | Full wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 19.69 → 20.42 | 1.091× | 3/6 | 6.50 → 6.28 s | 1.107× | 4/6 |
| 767 | 26.82 → 29.63 | 1.147× | 5/6 | 28.60 → 25.89 s | 1.117× | 5/6 |

All 4,826,112 vocabulary scores matched between both settings on the AVX-512 check. A shorter AVX2 control matched 804,352 scores without invoking the kernel. [Windows calling convention tests](results/desktop/mxfp4-panel/triple/prompt/windows/README.md) ran on Linux. The mapping competed with build files for memory in a 16 GiB VM. Disk reads and the number of positions each expert receives can affect these results.

Across the original trial and [three repeats with more memory available](results/desktop/mxfp4.md#three-repeats-with-more-file-cache), the 767-token prompt ran faster in 22 of 24 pairs, with a median paired speed ratio of 1.124×. At 128 tokens it won 15 of 24 and slowed down in one repeat. None of the runs established that the entire model stayed in RAM throughout.

For packed prompts of at least 32 tokens, `LLMCPU_MX_QUANT=1` divides single-slot activation conversion across workers and `LLMCPU_MX_ROUTE_ROWS=128` distributes strips of packed rows across them. These packed scheduling experiments are opt-in.

### Linux x86-64

The [Linux setup script](scripts/build_desktop.sh) checks the CPU before building. Use a C++17 compiler, Git, Python 3.11 or newer and `curl` for model downloads. The script reuses CMake 3.24+ and Ninja when available. If a build tool is missing, it installs pinned versions inside `.venv` using Python's `venv` and pip. Only the first setup needs network access. Model downloads are separate.

```sh
scripts/build_desktop.sh --check-cpu
scripts/build_desktop.sh
python3 scripts/fetch_desktop.py granite-moe
python3 scripts/local.py granite-moe "Explain CPU caches." --ctx 2048 --steps 96
```

The normal build includes AVX2, AVX-VNNI and AVX-512 paths with runtime selection. It runs the kernel suite and stock dispatch checks. With GNU binutils installed, it also checks the generated instruction encodings. To rebuild with existing files, run `scripts/build_desktop.sh --offline`. Set `JOBS=2` before the command to limit parallel compilation on a low-memory host.

To test the AVX2 fallback even on a VNNI-capable CPU, build the normal version first and then run the commands below. The isolated build in `build/desktop-avx2` omits the EVEX assembly object and the AVX-512 attention functions, and replaces VNNI instructions in the base assembly with traps. GNU binutils also [checks the generated attention object](results/desktop/avx512/fallback/restricted/README.md). The comparison runs actual uncached requests and checks the output token IDs.

```sh
scripts/build_desktop.sh --offline --test-avx2
python3 scripts/check_desktop_avx2.py granite-moe --cases 32 code --weights repack
```

To exercise the Windows assembly calling convention on a Linux development machine, use the normal static build with GNU binutils. No model files are needed.

```sh
python3 scripts/check_win64_abi.py --build-dir build/linux
```

The [checker](scripts/check_win64_abi.py) compiles the `_WIN32` paths as ELF objects and relinks the existing kernel tests in a temporary directory. An [assembly adapter](tests/win64_abi.S) passes up to six integer or pointer arguments, reserves the Win64 home space and checks preserved general registers, XMM6–XMM15 and MXCSR control bits on return. A deliberate XMM6 overwrite must trigger the detector before the suite runs. Each run reports how many distinct entry points it reached.

On the AVX-512 test VM with the [Q5_K kernels](results/desktop/mapped-q5.md), default dispatch reached 255 of 437 entry points, 256-bit dispatch reached 190, AVX2 reached 81 and stock reached 21. These sets overlap. The test omits PE unwind directives. The Windows loader, exception handling and Windows C++ integration still need native testing.

To find the most expensive operators on your machine, add the optional profiler. This builds both the ordinary server and a separate instrumented executable. The matrix trace includes logical bytes selected by the router and estimates of weight reuse. Profiling adds overhead. Use the ordinary server for latency measurements.

```sh
scripts/build_desktop.sh --offline --with-profile
python3 scripts/profile_desktop.py granite-moe --inputs 128 --outputs 33 --matrices
python3 scripts/profile_desktop.py gpt-oss-20b --inputs 128 --outputs 33 --matrices --weights mapped
```

For manual setup with GCC, Ninja and CMake, use the following commands. In a Windows checkout shared with WSL, keep the build trees distinct.

```sh
git clone --branch b13171 --depth 1 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target check-kquants check-desktop-logits pack-palette fit-screen llama-server llama-bench --parallel 8
build/linux/bin/check-kquants
python3 scripts/local.py ./model.gguf "Explain CPU caches."
```

Skip the clone if the dependency is already present. Linux checks `build/desktop/bin` and then `build/linux/bin`. `--server` treats a custom path as external and disables the private weight cache. Windows and Linux use different file identities for prepared weights.
