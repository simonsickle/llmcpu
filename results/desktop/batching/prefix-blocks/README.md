# Complete prompt blocks on a single CPU slot

For the released `--reuse-prefix` option, see [the user guide](../../../../DESKTOP.md#shared-documents), [production measurements](release/summary.md), [command checks](release/commands/README.md) and [Linux rebuild checks](release/rebuild/README.md). This page preserves the first Qwen3 pilot and its separate executable.

[The Qwen3 0.6B directory proof](q3-directory.md) compares eight sequential requests to one server per policy. A cache hit must comprise a whole number of 256-token chunks and stop before the final token of each prompt. This leaves the original last-layer output selection intact. Sampling a response does not turn it into verified prompt state.

The Qwen3 proof covers 64 output steps with 151,936 FP32 scores per step. Blocks matched all 64 full-row hashes, 64 output IDs and eight text digests. It reused 7,168 of the 7,619 later prompt tokens. Ordinary automatic caching reused 7,574 and changed 56 score hashes. All generated IDs and text digests still matched. A hash mismatch does not quantify the size of a numerical difference. These score runs give no timing estimate.

The [partial-block controls](partial/README.md) ask whether the last 256-token chunk can be shortened. On Qwen3 0.6B, 26 carefully aligned cuts reproduced the full vocabulary at 78 output positions. On Granite, these cuts changed all 78 score rows and two text responses. This rules out using the same shortcut for both models.

On a [directory question](partial/summary.md), reusing 1,024 positions matched fresh processing on both models. Taking another 96 on Granite changed all eight score rows despite matching the generated text. Taking the entire shared prefix changed six of the eight IDs. Qwen3 had only 64 queries left at the block boundary. Both cuts beyond that boundary violated its rule and changed all 16 score rows across the two runs.

The [Qwen3-only server](partial/qwen/README.md) checks the model, input layout and execution path before taking a shorter cut. Ten runs matched all 86,299,648 checked scores per policy, including the AVX2 repetitions. On eight chat questions the server evaluated 1,424 prompt tokens compared with 2,352 under complete-block reuse. The [answer checks](partial/qwen/summary.md) also show why model quality matters. Only two answers matched the requested fields exactly, including in the fresh reference.

The [experimental command](partial/qwen/cli/README.md) also accepts JSON Lines. On the [eight raw prompts and eight chat questions](partial/qwen/cli/summary.md), partial reuse saved 912 and 928 prompt evaluations respectively. Both policies returned identical output bytes and matched all 15,801,344 checked scores. The raw prompts reached the eight-token answer limit every time. All eight chat answers stopped naturally.

In [four timed pairs per workload](partial/qwen/times/README.md) the same eight requests to a running server finished 1.49× as fast on raw inputs, 1.39× on chat and 1.10× on the shorter field questions. All 12 pairs finished sooner. The first complete chat response took longer, with a median of 998 ms versus 779 ms. The time saved came mainly from later prompt processing.

Starting a new process and server for each [serial command](partial/qwen/cli/summary.md#complete-process-timings), partial reuse finished sooner in all 12 pairs. The median paired speedup was 1.44× for chat, 1.07× for fields and 1.32× for raw prompts. The first chat answer arrived in 1.125 seconds compared with 1.549 seconds for whole blocks. The first answer took longer in one field pair and one raw pair. Output bytes matched throughout. Both policies returned the exact requested value on two of eight chat questions, two of eight field questions and none of the capped raw prompts.

Interleaving the two documents in an [eight-request window](partial/qwen/cli/summary.md#complete-process-timings) gave similar results. With the same scheduling policy in both arms, partial reuse won all 12 pairs. Median startup-to-exit time fell from 9.11 to 6.57 seconds for chat, 6.26 to 5.36 for fields and 9.47 to 6.84 for raw prompts. The median paired speedups were 1.40×, 1.18× and 1.35×. The two policies produced identical output bytes and the same exact-answer counts as the serial commands.

The [long-context experiment](long/README.md) extends the mapped slot beyond 2,048 tokens. On Granite, three different questions about an expanded staff directory required 3,415 prompt evaluations instead of 9,559 in total. A separate control filled the context with 4,086 prompt tokens, eight generated IDs and two spare positions.

The [three-document experiment](banks/README.md) tests alternating requests without reading ahead. It can keep three separate prefixes in memory. On four requests per model, it reused 256 tokens that a single slot missed. The second and third KV streams together cost 448 MiB on Qwen3 and 192 MiB on Granite.

The [eight-request scheduling experiment](window/README.md) keeps one set of keys and values. It groups related questions within the next eight input rows. Across three interleaved documents, this increased reuse from 768 to 5,120 prompt tokens on both models. [All four plain-text command pairs](window/commands/summary.md) finished sooner on each model, at 1.87× on Qwen3 and 1.79× on Granite. The client writes answers in input order, so earlier questions can wait for later ones to finish. On Qwen3 the second answer arrived at 17.11 seconds instead of 8.85.

With chat formatting on the same questions, the median of the paired ratios reached 1.93× on Qwen3 and 1.84× on Granite. Both models finished sooner in all four pairs. The [partial-window study](window/tail/README.md) lets the last request move when the input ends early. This saved another 256 prompt tokens on each model and allowed the second output after four completions instead of six. The study also shows when changing the final request can delay the second answer.

The [second-answer experiment](window/tail/second/README.md) keeps the same requests or fewer ahead of answer two when reordering the final partial window. It preserved the extra 256-token saving on the measured directory. Exhaustive tests on 625 four-request layouts checked the best possible reuse subject to this constraint.

The [dense model study](dense/README.md) tests the same rule on Qwen2.5 1.5B and Qwen3 4B. On Qwen2.5, the first eight requests matched fresh computation at all 64 output positions, including all 9,723,904 scores. The prototype used 7,168 previously computed prompt tokens. The [verified runs](dense/summary.md) distinguish correctness checks from timing measurements.

For GPT-OSS 20B, the [original sliding-window cache](gpt-oss/ring/README.md) matched fresh computation when the server reused 768 prompt tokens after rewinding 255 or 256 positions. The [257-position rewind](gpt-oss/ring/summary.md) changed all eight later score rows, including the following request with a shorter rewind. The IDs and text stayed identical. The [larger cache](gpt-oss/pilot/README.md) changed all 12 score rows on a long prompt sequence even with reuse off. These checks use deliberately aligned inputs and ordinary server caching. They give no timing estimate.

With shorter rewinds of ten and nine positions, the same 512-cell sliding cache worked across [512, 768 and 1,024 shared prompt tokens](gpt-oss/ring/summary.md). Each follow-up required six new prompt evaluations. All 36 output IDs and all 7,239,168 FP32 scores per policy matched. The amount of shared text can exceed the ring size because only the recent history matters to the sliding layers.

The [guarded GPT-OSS experiment](gpt-oss/integrated/README.md) replayed the failing input. It recomputed the request after 257 positions and successfully reused 768 tokens on both following questions. All 16 score rows matched the earlier release. The [verified records](gpt-oss/integrated/summary.md) distinguish score checks from timed requests.

A [six-request boundary test](gpt-oss/integrated/raw/ossblocks58-limits.json) exercised all three rewind distances on the same slot. The server reused 768 prompt tokens after 255 and 256 positions, recomputed after 257, reused 768 again after one position and reset for an unrelated prompt. All 21 generated IDs and 4,222,848 vocabulary scores matched the reference.

In a [separate answer-format test](gpt-oss/integrated/raw/ossblocks58-final.json), the prompt already opened GPT-OSS's final answer channel. All three policies answered the arithmetic questions with exactly `2`, `5` and `7`, then stopped naturally. The two follow-ups processed 93 of 349 prompt tokens with reuse. All six output positions matched across the vocabulary. Changing the channel changes the model's input, so this comparison holds that format fixed.

In [three chat requests](gpt-oss/integrated/summary.md#chat-paired-timings) GPT-OSS stopped naturally after 18 tokens each. Guarded reuse cut median time for the three requests from 23.15 to 14.36 seconds. The median paired speedup was 1.58×, with four wins in four pairs. The first question took 8.20 seconds with reuse enabled and 7.58 seconds with recomputation. Together, the two follow-ups finished 2.43× as fast, mainly from skipping 256 prompt tokens each. Their combined generation interval showed no consistent gain.

On the [five-question directory workload](gpt-oss/integrated/summary.md), GPT-OSS 20B took 65.67 seconds with recomputation and 21.92 seconds with guarded reuse on three CPU workers. Reuse won all four pairs. The median paired ratio was **2.98×** for the requests and **2.94×** with server setup included. Each follow-up skipped 512 prompt tokens. Across the four follow-ups, the total wait for first tokens fell from 50.88 to 5.90 seconds. Generation time was similar. The initial question had no cached prompt and took 13.34 seconds with reuse enabled, compared with 12.51 seconds in the control.

On [five questions with different prompt lengths](gpt-oss/integrated/raw/ossblocks58-directory.json), each of the four follow-ups reused 512 IDs. That reduced the number of prompt IDs processed from 2,790 to 742. All 40 sampled IDs and the corresponding 8,043,520 FP32 scores matched fresh inference. This comparison counts repeated work saved.

[Eight shorter requests](gpt-oss/integrated/raw/ossblocks58-edges.json) tested prompts around the first complete block, including a prompt that continued with tokens from an earlier answer. Three requests reused 256 prompt tokens each. All 21 output IDs and 4,222,848 FP32 scores matched fresh inference, including the final return to a 256-token prompt.

The [rewind checks](gpt-oss/guard/README.md) exercise how the server assigns cache positions. Across 85 synthetic requests they verified 45 hits and 40 full resets. A deliberately inconsistent write position breaks the expected ordering. The study explains why the one-slot queue starts at zero and clears the cache on a miss.

The [GPT-OSS command checks](gpt-oss/commands/README.md) use the experimental server and command from the same build. The first check covered three chat prompts of 339 tokens each with a four-token output limit. Recomputing and reusing returned byte-identical JSON Lines. This check was untimed.

The [combined command](gpt-oss/answers/README.md) keeps the ordinary chat prompt and returns only a validated final answer. On the same arithmetic questions with enough output space, the two settings returned three correct answers. Reuse processed 505 prompt IDs instead of 1,017. Both matched all 10,858,752 checked scores across 54 generated positions. Those positions include intermediate tokens, even though the client leaves them out of the displayed answer.

At a [four-token limit](gpt-oss/answers/summary.md), neither setting had a completed answer. Each returned three JSON nulls and preserved the first four sampled decisions per question. With the explicit `--answer-only` prompt, both returned three correct answers in six generated tokens. This option changes the input, so the token counts alone give no estimate of speedup on ordinary chat.

Six [separate command runs](gpt-oss/answer-cli/README.md) repeated these three cases with and without reuse. Each launched the unmodified client and verified the complete output bytes against the corresponding score check. Across the 18 JSON Lines responses, both policies returned the same twelve completed answers and six nulls in total.

An [earlier nine-request test](gpt-oss/final-window/summary.md) mixed arithmetic with fictional directory questions using the explicit final-channel prompt. Reuse reduced prompt processing from 4,187 to 1,627 IDs and matched all 4,021,760 scores. Seven of the eight completed answers matched the requested facts, including a repeated question. A one-token limit yielded a null. Both ordinary commands reproduced all nine lines byte for byte.

## Offline verification

Use Python 3.11+ in this directory. `test_reuse.py` creates deterministic in-memory examples. Neither tests nor report generation load model files, launch servers, require installed packages or access the network. Set `proof` to the unmodified score JSON. The first two checks pin the exact recorded bytes against the [machine-readable summary](q3-directory.json) and the Markdown table.

~~~sh
proof=raw/reuse50-directory_qwen3-0.6b.json
sha256sum -c SHA256SUMS
python3 -BS test_reuse.py
python3 -BS report.py --sources . --json --check q3-directory.json "$proof"
python3 -BS report.py --sources . --check q3-directory.md "$proof"
~~~

For other studies, pass one or more score files and any corresponding timing files in any order. Each timing file must identify a supplied score file by the SHA-256 of the exact bytes. Reformatting a score file invalidates its link to the timing record. Each new file is written exclusively. The optional `--sources` checks the original launcher scripts.

~~~sh
python3 -BS report.py "$proof" "$timing" --sources "$launcher" --out comparison.md
python3 -BS report.py "$proof" "$timing" --json --out comparison.json
python3 -BS report.py "$proof" "$timing" --check comparison.md
~~~

The validator checks model identity, the expected executable SHA-256, explicit multiplication markers, ordered requests, token types and lengths, uncached and cached prompt counts, block decisions, answer and score hashes, and clock consistency. It recomputes automatic reuse from the previous prompt plus every generated token except the last. The last ID is sampled and delivered without being decoded into the cache. It recomputes block reuse by walking complete prompt chunks and excluding each terminal prompt token. The boundary fixture deliberately repeats a 769-token input.

The launcher checks slot views, score positions, vocabulary widths and delivery traces in order. The archived JSON retains digests and prefix decisions. It does not include the raw slot-view stream or FP32 values. An independent audit can check the recorded hashes and recover all comparisons, but cannot replay the tokenizer or independently regenerate the float arrays. The question fixture asks for a field in a public staff directory. This study does not score the truth of the answers.

## Replay inputs

We ran the [first pilot](candidate.patch) in a dedicated benchmark server. The [launcher](run.py) requests one slot without context shifting, saved state or model switching. It clears inherited model options and verifies actual token counts. The score check rejects a retry that splits a prompt into additional calls. The pilot does not track changes to the slot from a disk restore. Use a fresh server for this experiment. The [fixture](scenarios.py) uses the [fictional staff directory](../../document-alignment/staff.csv).

The recorded build uses llmcpu revision `800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da` with the complete-prompt patch. Use the pinned checkout's `scripts/local.py`, `scripts/weight_cache.py` and `results/desktop/document-alignment/staff.csv` with its normal CPU build and model location. The raw candidate patch SHA-256 is `beeaef9b85edd6b8ad99dcbc6205422c25c133445c7ce9ca281e4b60c255baef`. The staged Git diff for the same edits has SHA-256 `32b09e1917e8939b5d5171417fe7c9e46dfa8e4c5807a946765b35b9534c88cd`. A fresh build may produce a different server digest. Pass `--server-sha` to the validator with the exact digest of that binary for a local replay.

| Input | SHA-256 |
| --- | --- |
| Recorded CPU server | `75c87275d374f0c650dc6a2be10665245fd8700e18db8381daf85137da2e8981` |
| run.py | `534c102b19902d503e991721553384baf760f7059dee9d358cd97fcdee42ea71` |
| scenarios.py | `29f33e969ec37e6ca35f8dab5a6fa0327bd6f78f0cc42af766a6283e49a90d77` |
| scripts/local.py | `cbb477dea0e888e3d05e36c1c3bb7032144df609a3e76bcb542c04601574e7ad` |
| scripts/weight_cache.py | `7c52c2ccf9629338d40dfe12a11418dc0d33ade3ef4bf64611b64aac5bef55d6` |
| staff.csv | `b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c` |

Run on Linux with CPUs 0, 2 and 4 available and AVX-512 VNNI. Set `launcher` to the absolute path of this directory in the current repository. The comparison uses the [pinned source](https://github.com/simonsickle/llmcpu/commit/800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da) in a separate disposable checkout. From that checkout, apply the patch, use the [Linux build instructions](../../../../DESKTOP.md#linux-x86-64) and install the pinned Qwen3 0.6B weights. Choose fresh output paths.

~~~sh
set -eu
git apply "$launcher/candidate.patch"
scripts/build_desktop.sh
python3 scripts/fetch_desktop.py qwen3-0.6b
c++ -std=c++17 -Isrc/desktop "$launcher/limit.cpp" -o build/prefix-limits
build/prefix-limits
server=build/linux/bin/llama-server
proof=build/directory-scores.json
timing=build/directory-times.json
taskset -c 0,2,4 python3 -BS "$launcher/run.py" qwen3-0.6b --repo . --binary "$server" \
  --weights mapped --scenario directory --steps 8 --scores --out "$proof"
taskset -c 0,2,4 python3 -BS "$launcher/run.py" qwen3-0.6b --repo . --binary "$server" \
  --weights mapped --scenario directory --steps 8 --proof "$proof" --rounds 4 --out "$timing"
python3 -BS "$launcher/report.py" --sources "$launcher" --server-sha "$(sha256sum "$server" | cut -d' ' -f1)" "$proof" "$timing"
~~~

Use `--scenario edges --steps 3` for a separate boundary proof, or add `--avx2` for an independent restricted-ISA study. Do not combine their timings. Every reported comparison stays within one model, layout, binary, ISA setting and prompt sequence.
