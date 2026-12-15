# Prefix reuse with three live documents

[Checked results](summary.md) · [Per-request cache counts and paired statistics](summary.json) · [Build inputs](sources.json) · [Capture hashes](manifest.json)

A user can alternate between documents A, B and C, asking the next question only after reading the last answer. Keeping just the preceding prompt loses most of the useful prefix. This Linux CPU experiment gives each of three server slots its own KV cache. The [client](banks.py) reads one request, waits for the answer and yields it before reading the next. All slots use the same mapped model and three CPU workers. The client never submits concurrent generations or reorders requests.

**Memory cost.** Each 2,048-token F16 KV stream stores two tensors per layer. The payload in bytes is `2048 × 2 × 2 × layers × KV heads × head width`. Two additional streams cost **448 MiB on Qwen3 0.6B** and **192 MiB on Granite 1B A400M**. Other allocations, memory mappings and page residency also affect the recorded process peaks. One slot suffices when the same document repeats every time. A fourth document may evict a useful earlier prefix.

## Which tokens can be reused?

The [questions](questions.py) interleave three versions of a [fictional directory](../../../document-alignment/staff.csv). Two share an opening section. Only consecutive complete 256-token blocks at the start of both prompts are eligible. The last token of each prompt and every generated token are excluded. The client scores each bank by eligible prefix length. Ties prefer the least recently used bank, then the lowest slot ID. When the best match is partial and another bank has no reusable blocks, the client preserves the partial match and fills the free bank. It commits prompt IDs only after the server returns the expected cached and processed counts.

All comparisons use the same binary, worker mask, raw input IDs, seed 1 and greedy host sampling. Each prompt requests the fixed output count even on EOS. Servers run with mapped CPU weights, a 2,048-token logical batch and 256-token microbatches on CPUs 0, 2 and 4 of an AMD EPYC 9V74 VM. The one-slot controls use either fresh prefill or [adjacent block reuse](../README.md). Banks use a 6,144-token total context divided equally across three separate streams. The experimental [launcher](run.py) overrides the helper's single-slot option with the b13171 short option `-np 3`. It checks the resulting slot count, serial execution policy, context per bank, and native block and payload fields before use. The patch is for this experiment. It adds no three-bank option to the released command-line client.

| Case | Requests | Outputs per request | Purpose |
| --- | ---: | ---: | --- |
| smoke | 4 | 3 | Three initial branches, then a return to the first |
| directory | 8 | 8 | Interleaved directory questions with AVX-512 VNNI |
| edges | 13 | 3 | Four branches, eviction and prompt lengths around the 256 and 512 cuts |
| avx2 | 8 | 8 | Same directory with both VNNI and AVX-512 disabled |
| time | 8 | 8 | Paired adjacent and bank launches linked to the unrestricted directory proof |

The directory sequence is A, B, C, A, B, C, A, B. The adjacent policy can reuse 768 tokens across the queue. Banks can retain 1,024 tokens on each of the last five prompts, giving 5,120 total. These counts alone do not establish a reduction in elapsed time.

## Evidence and limits

Each score check compares all three policies. Every recorded score digest covers the complete FP32 vocabulary vector before sampling. The independent [validator](verify.py) reconstructs each cache decision, physical slot, input extent, position, score marker and delivered ID. The matching input arrays, output IDs, response digests and score digests are required within each ISA setting. The unrestricted directory case also checks the fresh outputs against fingerprints from the earlier one-slot interleaved run. The [source record](sources.json) identifies that reference and its prompt and response digests. Stored hashes permit comparisons and cannot recover logits or assess answer quality.

Timing mode requires the exact original directory proof. It disables logit hashing, keeps delivery and prefix checks and alternates server launch order across four pairs. Adjacent runs first in pairs one and four. The queue clock includes tokenization, assignment, HTTP streaming and completion checks. Server setup and post-run transcript validation are separate. The peak resident measurement is Linux `VmHWM` for the server process at the end of the queue. The raw captures include both initial and final memory observations. Timings from score runs are excluded.

## Verify offline

Use Python 3.11 or newer from the repository root. These commands require neither weights nor a server. Add `--complete` to the archive check to require all ten reports. Each raw report and console log is stored as a separate gzip member. For a lossless copy use `archive.py --extract NEW_DIRECTORY`.

~~~sh
study=results/desktop/batching/prefix-blocks/banks
python3 -BS "$study/archive.py"
python3 -BS "$study/offline.py"
python3 -BS "$study/test_banks.py"
~~~

## Reproduce in an isolated export

Use Linux x86-64 with AVX-512 VNNI, [desktop build tools](../../../../../DESKTOP.md#linux-x86-64), and an available CPU set of 0, 2 and 4. The original server used GCC 14.2. A local executable can have its own digest. Run the score checks before the timing trials.

~~~bash
set -euo pipefail
study="$PWD/results/desktop/batching/prefix-blocks/banks"
base=567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a
work=$(mktemp -d)
source="$work/source"
out="$work/results"
mkdir "$source" "$out"
git archive "$base" scripts src/desktop tests | tar -x -C "$source"
(
    cd "$source"
    gzip -dc "$study/candidate.patch.gz" | git apply -
    python3 -BS "$study/archive.py" --source "$source"
    JOBS=3 bash scripts/build_desktop.sh
    python3 scripts/fetch_desktop.py qwen3-0.6b
    python3 scripts/fetch_desktop.py granite-moe
)
binary="$source/build/linux/bin/llama-server"
run=(taskset -c 0,2,4 python3 -BuS "$study/run.py" --repo "$source" --binary "$binary")
export OPENBLAS_NUM_THREADS=1
for key in q3 granite
do
    model=qwen3-0.6b
    if [[ $key == granite ]]
    then
        model=granite-moe
    fi
    for mode in smoke directory edges avx2 time
    do
        options=(--scenario directory --steps 8 --scores)
        case "$mode" in
            smoke|edges) options=(--scenario "$mode" --steps 3 --scores);;
            avx2) options+=(--avx2);;
            time) options=(--scenario directory --steps 8 --rounds 4 --proof "$out/cross54-directory-$key.json");;
        esac
        name="$out/cross54-$mode-$key"
        "${run[@]}" "$model" "${options[@]}" --out "$name.json" > "$name.log" 2>&1
    done
done
python3 -BS "$study/archive.py" --fresh "$out"/*.json --complete \
    --server-sha "$(sha256sum "$binary" | cut -d' ' -f1)"
~~~

Only original captures from the pinned executable belong in the archive. Import new originals using `--add` followed by JSON paths with same-stem logs. An existing capture must match byte for byte. A new timing record needs its corresponding score report in the archive or in the same import.
