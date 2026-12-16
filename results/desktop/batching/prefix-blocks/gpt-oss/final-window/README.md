# GPT-OSS final answers with a reusable prompt

[Results](summary.md) · [Original hashes and counts](manifest.json) · [Study driver](driver/study.py) · [Later answer checks](../answers/README.md)

This historical CPU test runs GPT-OSS 20B MXFP4 with `--answer-only`. It starts generation in the final channel, which changes the prompt and can affect accuracy. The [queue](driver/candidate/scripts/batch_prompts.py) and [answer parser](driver/candidate/scripts/oss_answer.py) run on top of the [earlier server and launcher helpers](../integrated/source.json). Although this queue included a window planner for other models, GPT-OSS runs in input order and rejects `--prefix-window`.

Each score test starts separate servers for recomputation and reuse. The setup uses mapped weights, logical CPUs 0, 2 and 4, three workers, a single 2,048-token slot and a 512-cell sliding cache. The observer requires AVX-512 VNNI operation markers. Reuse keeps complete 256-token blocks when the [cache guard](../guard/README.md) permits the rewind.

* **Smoke** asks for a pickup code twice. The second attempt has a one-token budget.
* **Complete** asks for that code, three arithmetic results and three fictional directory fields. It repeats the first directory question with a one-token limit and then with the original budget. Each limit control requires a null response.
* **Replay** runs the ordinary CLI twice, reuse first, without the score observer. Each command must produce the same ordered JSON Lines as the complete proof, with exit code zero and empty stderr.

The [original verifier](driver/protocol.py) checks the recorded launch conditions, cache counts, score hashes, reply parity and required stops. The live observer compares sampled ID histories and verifies each delivery. A pass requires the correct pickup code. The table scores every non-limit answer separately against the expected text after trimming whitespace. The test repeats questions and measures no latency or general answer quality.

The compressed captures preserve the original JSON, including input IDs, validated final replies or nulls, and per-position hashes. They omit intermediate messages, native diagnostic streams and raw score vectors. The ordinary CLI record contains only receipts. The offline check reconstructs its output hashes, including every newline, from the complete proof.

## Verify offline

From the repository root with Python 3.11 or later, run the following commands.

~~~bash
d=results/desktop/batching/prefix-blocks/gpt-oss/final-window
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py" --complete
~~~

Use `--extract DIR` with a new directory to recover the originals. Without `--complete`, the checker accepts a partial archive. To append new records, use `--add` with unused original `ossfinal61-window-MODE.json` files and their matching console logs in the same directory. The command replay requires the exact complete proof.

## Repeat on Linux

Use the exact [server binary](../integrated/build-inputs/binaries.sha256) and model identified in the manifest. A different build digest fails the original driver. Follow the [source setup](../integrated/README.md#recreate-the-source-and-run) through the environment export, then run these commands in the same shell. Keep the two overlay files in the driver directory so the server checkout retains its original script hashes.

~~~bash
d="$study/../final-window"
repo="$work/repo"
mkdir -p "$repo/build/linux/bin"
ln -s "$(realpath "$server")" "$repo/build/linux/bin/llama-server"
python3 -BS "$d/archive.py" --source "$repo"
for mode in smoke complete replay
do
    opts=()
    if [[ "$mode" == replay ]]; then opts+=(--proof "$work/complete.json"); fi
    taskset -c 0,2,4 python3 -BuS "$d/driver/study.py" "$mode" --repo "$repo" \
        "${opts[@]}" --out "$work/$mode.json" >"$work/$mode.log" 2>&1
    python3 -BS "$d/driver/study.py" check --repo "$repo" "${opts[@]}" --out "$work/$mode.json"
done
~~~
