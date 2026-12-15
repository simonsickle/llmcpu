# GPT-OSS prefix reuse on the original sliding-window ring

**At a shared boundary of 768 IDs, ordinary prompt reuse matched fresh inference on every output ID, text and score digest.** The server retained the original 512-cell sliding-window attention cache. Rewinding just 10 and 9 decoded positions let the next two requests reuse 768 prompt IDs each and process six new prompt IDs each. Each of the 12 rows included all 201,088 FP32 scores. See the [verified cases](summary.md), [first report](raw/oss-ring57-768.json) and [console record](raw/oss-ring57-768.txt).

The [full-cache pilot](../pilot/README.md) changed all 12 score digests on this same history when only the allocation changed. This probe uses its **Original** fresh arm as the reference. The rejected larger-cache result remains in that archive. The check here passed with the original 60 MiB of KV tensor data, including 12 MiB for sliding-window layers. The attention window remains 128 positions. No speed measurement is included.

## Method

The [runner](ring.py) imports the frozen pilot collector. It removes the pilot's full-cache switch before the server builds its actual argument list. Each launch must match the Original arm's command, runtime controls and startup evidence, including the logged 512-cell and 2,048-cell FP16 stores. The server uses ordinary longest-prefix reuse on two later requests. No new native code or custom block guard is enabled. The input IDs deliberately share exactly one, two, three or four complete 256-token blocks.

The other pilot settings apply unchanged. Each single-slot CPU launch uses three workers for prompt processing and decode, Linux masks covering CPUs 0, 2 and 4, the pinned GPT-OSS 20B MXFP4 mapped file, context and batch size 2,048 and microbatch size 256. The CLI defaults to recomputing prompts with checkpoints and external RAM caching disabled. The later Reuse requests explicitly set `cache_prompt=true`. Four greedy output IDs are requested with EOS ignored. The actual command, kernel markers and streamed response are in each JSON. The checks bind the public directory pieces, inputs, full pre-sampling score digests, every delivery, text, stop and cache metadata. Equal digests provide no timing or general answer-quality evidence.

The aligned 256 and 768 cases can use the same binary's exact archived fresh scores. `--fresh` also repeats those controls. Other boundaries and all custom tail cases require a fresh three-request control before the reuse launch. For a 1,024-token prefix the runner concatenates the directory's ID list twice and clips to a complete line, then inserts the remaining newline IDs. For `--tails A B`, directory IDs are inserted into the first two question suffixes to set precise rewind distances. This tests cache geometry with synthetic inputs. The third query remains short.

The rewind distance equals prior prompt length plus three already-decoded answer IDs minus the shared boundary. The final sampled ID has no cache entry. A long rewind can cross the end of the ring or leave too little old state to evaluate the suffix. The upstream [allocator and removal logic](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-kv-cache.cpp#L444-L466) and [prompt reuse check](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/tools/server/server-slot-sched.cpp#L13-L47) determine what survives. Each report records actual hits and differences. A missed expected hit or changed output gives REJECT. Score mismatches after the first differing ID may compare different histories. The summary lists the same-history subset separately.

## Validate or extend the archive

Run from the repository root with Python 3.11 or newer. Archive validation checks the original bytes, re-evaluates every capture and rebuilds its console transcript and summary. A complete negative observation is preserved. The strict individual checker returns 1 on a rejected case and 2 on invalid evidence. Use `check --review` to inspect complete negative cases without an error exit.

~~~bash
study=results/desktop/batching/prefix-blocks/gpt-oss/ring
python3 -BS "$study/archive.py"
python3 -BS "$study/test_ring.py"
python3 -BS "$study/ring.py" check "$study/raw/oss-ring57-768.json"
~~~

For a live replay, follow the [pilot source and executable instructions](../pilot/README.md#collection-and-source-identity) to set `server` and prepare `work`. The original first command used the runner under `local-runs/oss-prefix57/ring/`, defaults for the release source and executable, and output `local-runs/mx18/oss-ring57-768.json`. Each invocation hashes the full GGUF under an advisory lock. Reuse a source export but choose a new report file each time.

~~~bash
taskset -c 0,2,4 python3 -BuS "$study/ring.py" run --repo "$work" --server "$server" \
    --boundary 768 --capture-only --out "$work/ordinary.json"
python3 -BS "$study/ring.py" check "$work/ordinary.json"
~~~

Other probes set `--boundary 512` or `--boundary 1024`, or add `--tails 255 256` or `--tails 257 255` at 768. The capture option permits continuing after a complete rejection while retaining the verdict. To extend this exact series, keep each original `local-runs/mx18/oss-ring*.json` with its adjacent `.log` and supply only new JSON paths to `archive.py --add`. The archive refuses replacement records. `archive.py --complete` additionally requires all five planned cases.
