# Linux stdin with a producer that waits for answers

[Results](summary.md) · [Per-round records](captures.json) · [Launcher change](release.patch.gz) · [Launch manifest](launch.sha256)

A program sends a question and waits for its answer before sending more work. The ordinary multi-slot client can finish the request while its input loop waits for a second line. The Linux `--live` option lets the client emit completed requests in input order while its standard input pipe stays open. It uses the existing server, model, task and decoding settings. The changed files are the [batch client](../../../../scripts/batch_prompts.py) and its [tests](../../../../tests/test_batch_prompts.py).

~~~bash
python3 scripts/batch_prompts.py granite-moe --live --slots 4 --ctx 256 --threads 3
~~~

Connect the producer's stdout to this command's stdin and flush each complete line. The last row needs a newline or EOF. Use `--live` for an actual Linux pipe, independent prompts and at least two slots. For file input or prefix reuse use the ordinary client.

## Measurements

The [driver](pipes.py) picks eleven questions from the [earlier workload](../eight/gaps/natural/check.py). It writes UTF-8 JSON Lines with CRLF endings, blank lines, implicit line numbers and explicit string and integer IDs. The five bursts contain 1, 3, 4, 2 and 1 complete requests. After each of the first four it leaves the following line partway through a multibyte character. The sender must receive every answer for that burst before sending the rest of the line. The final request has no newline and completes at EOF.

* The separate four-slot diagnostic uses no `--live` flag. A callback signals that the original worker future finished successfully. An input wrapper signals when the ordinary reader asks for a second line. The driver checks that no output is available at that point, closes stdin and requires the complete first answer and a clean exit. The diagnostic also records CPU kernel markers. Its clocks are excluded from the comparison.
* The other launches run the ordinary Python command in a fresh process without instrumentation. One serial slot and four and eight live slots use repacked weights, contexts of 256 positions each and three CPU workers on Linux CPUs 0, 2 and 4. The driver checks each output byte, row order, prompt and generation counts, stop type, stderr and exit code. Both natural and capped completions must occur. The AVX2 run sets `LLMCPU_AVX512=0` and `LLMCPU_VNNI=0` and has a separate serial reference. The historical match count covers text hashes, stops and both token counts. These tests check delivery, not answer quality or individual token scores.
* Timing requires both passing checks for that model. Each round compares one, four and eight slots. All six permutations run once with no artificial producer delay. The clock starts before launching Python. Reply times end on the first pipe read containing the corresponding full line. The later interval covers the time from the first through the last reply. Whole command includes shutdown. Checking the model hash before the series can warm file pages.
* These results apply to this burst pattern. A producer sending one question at a time cannot exploit multiple slots, and slow early questions can delay later replies. The comparison changes the number of slots as well as the client loop. It cannot isolate the loop's cost on an ordinary file queue.

## Offline verification

The launcher starts with the [352 historical source paths](../prefix-blocks/dense/partial/launch.sha256) and checks `scripts/table_prompts.py` and `tests/test_table_prompts.py` against their [published hashes](../prefix-blocks/dense/long/focus/after.sha256). The three gap scheduler files bring the count to 357. Only `src/desktop/raw_ready.hpp` can raise it to 358. It checks every path, excluding the server and driver from these counts.

Run from the repository root with Linux and Python 3.11 or newer. The tests use local pipes and synthetic replies. Add `--complete` to require all six captures. Add `--history` to compare [the base source](parent.sha256) with the [recorded revision](base.txt) and replay both the archived patch and its [generator](patch.py). The [collector](collect.py) checks raw records and transcripts, recomputes paired statistics and uses the [shared archive writer](../prefix-blocks/dense/partial/collect.py).

~~~bash
set -euo pipefail
d=results/desktop/batching/live
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/test_pipes.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/test_collect.py" --pins "$d/launch.sha256" -v
python3 -BS "$d/collect.py"
~~~

## Repeat the command comparison

Use a clean source tree at the base revision and set `s` to its absolute path. Apply the patch, provide the expected models under `$s/models` and build the [Linux runtime](../../../../DESKTOP.md#linux-x86-64). These two changed Python files use the same native binary for all arms. A rebuilt executable can have a different hash. The preparation step expects ledgers for the base, trial source and two changes beside the new launch manifest.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/live"
w=$(mktemp -d)
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --forward --batch
(cd "$s" && sha256sum -c --quiet "$d/source.sha256")
cp "$d"/{parent,source,after}.sha256 "$w/"
server=$(sha256sum "$s/build/linux/bin/llama-server" | cut -d' ' -f1)
args=(--source "$s" --pins "$w/launch.sha256")
python3 -BS "$d/pipes.py" prepare "${args[@]}" --server-sha "$server"
python3 -BS "$d/pipes.py" preflight "${args[@]}" --server-sha "$server"
for k in granite q3; do
    tag="$w/live139-$k"
    cmd=(taskset -c 0,2,4 python3 -BS "$d/pipes.py")
    "${cmd[@]}" check "${args[@]}" --model "$k" --out "$tag-check.json" | tee "$tag-check.log"
    "${cmd[@]}" check "${args[@]}" --model "$k" --avx2 --out "$tag-avx2.json" | tee "$tag-avx2.log"
    "${cmd[@]}" time "${args[@]}" --model "$k" --out "$tag-time.json" \
        --proof "$tag-check.json" --fallback "$tag-avx2.json" | tee "$tag-time.log"
done
~~~
