# Full sliding-window storage changed GPT-OSS scores

**The larger cache failed the exactness test.** On the longer directory, changing only the sliding-window cache capacity changed all 12 full-vocabulary score rows. Reusing the prefix with that larger cache reproduced its own fresh scores exactly. Comparing only those last two configurations would have hidden the change from the ordinary model. All three configurations returned the same greedy IDs and visible text for each prompt.

| Common prompt IDs | Three input lengths | Reused IDs on later requests | Rows changed by full storage | Rows changed by reuse within full storage | Verdict | Evidence |
| ---: | --- | --- | ---: | ---: | --- | --- |
| 256 | 263, 262, 262 | 256, 256 | 0/12 | 0/12 | Pass | [JSON](raw/quick.json) · [console](raw/quick.txt) |
| 768 | 775, 774, 774 | 768, 768 | 12/12 | 0/12 | Reject | [JSON](raw/long.json) · [console](raw/long.txt) |

Each row hashes 201,088 FP32 scores before sampling. Across the two directories this covers 4,826,112 scores per configuration. The 12 changed rows all have identical causal histories. Digests cannot identify individual differences or bound their magnitude. The results apply to this mapped GPT-OSS 20B MXFP4 file, these prompts and this executable. No elapsed times or general generation speedups are inferred.

## Why the storage size matters

GPT-OSS alternates 12 ordinary attention layers with 12 sliding-window attention (SWA) layers. The latter attend over 128 positions. The upstream [allocator](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-kv-cache-iswa.cpp#L68-L112) adds the 256-token microbatch and rounds up to a multiple of 256, giving 512 cells. With `--swa-full` it reserves all 2,048 cells and the [server](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/tools/server/server-context.cpp#L1464-L1474) permits longer rewinds. The model still uses its original attention window.

The start-up logs confirm 48 MiB of ordinary FP16 KV storage in every run. The SWA layers use 12 MiB normally and 48 MiB with full storage. The **36 MiB increase** is 1,536 additional cells × 12 layers × two K/V tensors × 512 values × two bytes. This counts allocated KV tensor data only. The longer prompt exceeds the physical ring capacity. A changed physical order or attention reduction could affect the scores. This comparison isolates the effect of the configuration switch and does not localize a specific arithmetic operation.

## Requests and controls

Each case starts three separate servers, in this order.

| Arm | Sliding-window storage | Prompt policy |
| --- | ---: | --- |
| Original | 512 cells | Fresh prefill on all three requests |
| Full | 2,048 cells | Fresh prefill on all three requests |
| Reuse | 2,048 cells | Fresh first request, then ordinary longest-prefix reuse |

The Linux server used one 2,048-token slot, a 2,048-token batch and 256-token microbatches on an AMD EPYC 9V74 VM. Three workers handled both prompt processing and decode. The Linux masks observed after each sequence were CPUs 0, 2 and 4 for all live server threads. This is an affinity snapshot. CPU-only, mapped weights, AVX-512 VNNI dispatch for MXFP4 and Q8_0, and the existing greedy CPU sampler were checked in each launch. There was no model warmup, rollback probe, context shift, checkpoint, external RAM cache, speculative decoding or unified KV pool.

The CLI uses `--no-cache-prompt` as the default. The explicit HTTP `cache_prompt` field is false for every Original and Full request and the first Reuse request. It is true on only the two later Reuse requests. Each later request in that arm processed six new prompt IDs. The terminal sampled ID is delivered without being decoded into the cache. Scores, slot and position traces, streaming IDs, text hashes and length stops are checked in order. The requests use seed 1, temperature zero and four output IDs, ignoring EOS to keep work identical.

The [fictional directory](../../../../document-alignment/staff.csv) supplies East, West and North branches. The tokenizer returns IDs and pieces with special-token insertion and parsing disabled. We retain whole directory lines and pad to the selected boundary with newline IDs. Three separate question suffixes begin with City, Desk and Team. Joining tokenized fragments makes ordinary reuse stop on a complete 256-token block. The verifier reconstructs all source bytes and the common prefixes including prior decoded answer IDs. The server's existing block guard excludes GPT-OSS and was disabled here. Natural text boundaries, arbitrary cuts, longer answers, ordinary EOS and the accuracy of the answers remain outside this pilot.

## Offline checks

Run from the repository root with Python 3.11 or newer. The [archive verifier](verify.py) checks every file digest, replays the independent [audit](audit.py), and reconstructs both original console transcripts. Both records belong in a valid archive, including the negative one. The second command also checks the release source commit in a full Git checkout.

~~~bash
study=results/desktop/batching/prefix-blocks/gpt-oss/pilot
python3 -BS "$study/verify.py"
python3 -BS "$study/verify.py" --git-source
python3 -BS "$study/test_gate.py"
python3 -BS "$study/audit.py" --review "$study"/raw/{quick,long}.json
~~~

Without `--review` the audit exits 1 on the long case. A malformed record exits 2. The score rows, startup messages, completion fragments and settings are recorded in JSON. The stored float digests cannot reconstruct the original arrays. The `.txt` files preserve the original console bytes, including the local report names.

## Collection and source identity

The existing [prefix release](../../release/README.md) supplied the executable. Its [manifest](../../release/sources.json) names the staged build tree. The `scripts`, `src/desktop` and `tests` trees of [25e0f88](https://github.com/simonsickle/llmcpu/commit/25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178) match that build. The launcher and audit here are byte-identical to the ones named in the captures. The model was [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8) at revision `41e8a94d15d62070b36cf4553a0250717ecf46b8`, file `gpt-oss-20b-MXFP4.gguf`, 12,109,566,624 bytes. Each invocation hashes the complete GGUF and server once, and checks unchanged file identities, sources and affinity between launches.

The original commands used the defaults `--repo local-runs/index-check/reuse51` and `--server build/reuse51/llama-server`. The executable SHA-256 is `4036aa5673063e219f3009078734743bbe1311316bf909912eb20150900e815b`. The runner rejects any other binary, even a rebuild from identical sources with a different hash. The shell exported `TMPDIR=/dev/shm`, `OPENBLAS_NUM_THREADS=1` and `PYTHONDONTWRITEBYTECODE=1`.

~~~bash
for mode in quick long
do
    taskset -c 0,2,4 python3 -BuS local-runs/oss-prefix57/run.py \
        --mode "$mode" --capture-only --out "local-runs/mx18/oss-prefix57-$mode.json"
done
~~~

For a fresh capture set `server` to the original executable path and `model` to the original GGUF path. The following commands create an isolated source export and fresh output files. The launcher requires the pinned helper modules and public fixture from that export.

~~~bash
set -eu
study="$PWD/results/desktop/batching/prefix-blocks/gpt-oss/pilot"
commit=25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178
work=$(mktemp -d)
git archive "$commit" scripts src/desktop tests results/desktop/document-alignment/staff.csv \
    results/desktop/batching/prefix-blocks/release/sources.json | tar -x -C "$work"
mkdir "$work/models"
ln -s "$(realpath "$model")" "$work/models/gpt-oss-20b-MXFP4.gguf"
python3 -BS "$study/verify.py" --source "$work"
export TMPDIR=/dev/shm OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for mode in quick long
do
    taskset -c 0,2,4 python3 -BuS "$study/run.py" --repo "$work" --server "$server" \
        --mode "$mode" --capture-only --out "$work/$mode.json"
done
python3 -BS "$study/audit.py" --review "$work"/{quick,long}.json
~~~

`--capture-only` lets a collection queue retain a complete negative result and continue. The stored verdict is unchanged. Each report path must be new.
