# Tuned Qwen3 attention for questions sharing a document

[Results](summary.md) · [Statistics and capture hashes](captures.json) · [Launcher change](release.patch.gz) · [Launch manifest](launch.sha256)

The [controller](tuned.py) compares two settings on the same three questions. A uses `--reuse-prefix`. B adds `--tuned-ops`. Both reuse complete 256-token blocks from the previous prompt in input order. The first prompt starts without a cache hit. This comparison isolates attention settings when prefix reuse is already active.

* [Qwen3 4B Instruct 2507 Q4_K_M](../dense/combined/serve/README.md) uses one 2,048-token slot. Each answer has four tokens.
* [Qwen3 0.6B Q8_0](../long/requests/README.md) uses one 4,096-token or 8,192-token slot. Each answer has eight tokens.

Both settings use mapped weights and three CPU workers on Linux CPUs 0, 2 and 4. The tuned profile requests [AVX-512 prompt attention](../../../avx512/prompt-attention/README.md), key transposition, uniform mask handling and paired decoding with prefetch. Each operation still checks the processor and request shape. A 2,048-token context never reaches the paired decode threshold of 2,049 visible keys. The independent client filters inherited operator switches, preserving CPU feature controls.

## What the check measures

The test uses the batch argument parser, JSON Lines queue and tokenization. It replaces the ordinary completion call with a fixed-length streaming request that ignores EOS and records IDs. The comparisons check prompt IDs, cache credit, generated IDs and vocabulary scores for each decision. This tests equal work and output identity. It does not grade answer accuracy or model natural stopping. The AVX2 check disables AVX-512 and VNNI on the same host.

For automatic CPU selection, the baseline must reproduce the earlier score vectors for its model and context. Qwen3 4B also has an earlier AVX2 reference. For Qwen3 0.6B the fallback checks use the historical inputs and cache credits, then compare the two current settings on AVX2. The [report](summary.md) separately compares the complete trajectories between automatic and AVX2 dispatch.

Each timing requires both score checks for the same model and context. Each setting starts its own server. One AB pair warms up the system. The four measured pairs run AB, BA, BA, AB. The queue clock covers all three requests on a running server. The first-token intervals separate the wait for the first question from the sum of the two follow-up waits. The server prompt interval sums prompt processing across the three requests. Operating-system caches can retain model pages between processes.

## Verify offline

From the project root use Python 3.11 or later. No GGUF or native executable is needed. The [collector](collect.py) replays every report and console transcript and recomputes the tables and checksums. Add `--complete` to require all nine reports. Add `--history` to apply the patch in a temporary directory and check the three [changed files](after.sha256) against [the original source revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113) in a repository with its SHA-256 Git history.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/tuned
python3 -BS "$d/test_tuned.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Run with the original Linux executable

The [server record](../../../avx512/prompt-attention/variants/control.json) identifies the exact combined Linux binary as `joint`. A fresh build can embed different paths and have a different hash. The controller requires this binary and the [base source hashes](../../../avx512/prompt-attention/variants/source.sha256). Start with a clean source export at the original revision. Set `s` to that export's absolute path, put the original executable at `$s/build/linux/bin/llama-server` and provide the original GGUFs in `$s/models`. Keep the benchmark files in this checkout and use an AVX-512 VNNI host with Linux CPUs 0, 2 and 4 available.

~~~bash
set -euo pipefail
d=results/desktop/batching/prefix-blocks/tuned
work=$(mktemp -d)
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
python3 -BS "$d/tuned.py" prepare --source "$s" --pins "$work/launch.sha256"
cmp "$d/launch.sha256" "$work/launch.sha256"
for n in 4096 2048 8192; do
    args=(--ctx "$n" --source "$s" --pins "$work/launch.sha256")
    file="$work/batch110-$n"
    cmd=(taskset -c 0,2,4 python3 -BuS "$d/tuned.py")
    "${cmd[@]}" check "${args[@]}" --out "$file-check.json" >"$file-check.log" 2>&1
    "${cmd[@]}" check "${args[@]}" --avx2 --out "$file-avx2.json" >"$file-avx2.log" 2>&1
    "${cmd[@]}" time "${args[@]}" --proof "$file-check.json" --fallback "$file-avx2.json" \
        --out "$file-time.json" >"$file-time.log" 2>&1
    python3 -BS "$d/tuned.py" audit --pins "$work/launch.sha256" --out "$file-time.json" \
        --proof "$file-check.json" --fallback "$file-avx2.json" | cmp - "$file-time.log"
done
~~~

For ordinary chat with the patched launcher and a [bundled Linux build](../../../../../DESKTOP.md#linux-x86-64), try the following with a JSON Lines file containing one question per line. Repeat the shared document before each question.

~~~bash
python3 scripts/batch_prompts.py qwen3-0.6b questions.jsonl \
    --reuse-prefix --tuned-ops --threads 3 --ctx 4096 --steps 16
~~~

Leave out `--partial-prefix` and `--prefix-window` with this profile. After the server exits, the launcher reports actual prompt and decode use on standard error. Standard output remains JSON Lines.
