# Eight-slot launcher verification

[Accepted replays](summary.md) · [Original failures and change record](correction.json) · [Capture ledger](captures.jsonl) · [Other launcher checks](../rebuild83/README.md)

The initial Qwen3 and Granite tests stopped at the same check. At eight slots the launcher passes **8 HTTP threads**. The original verifier expected 16. The launcher caps the HTTP pool at eight. The inference pool remains at three workers in all arms.

| Configured slots | Launcher HTTP threads | First check expected | Corrected check expects |
| ---: | ---: | ---: | ---: |
| 1 | 2 | 2 | 2 |
| 4 | 8 | 8 | 8 |
| 8 | 8 | 16 | 8 |

The [original checker](../rebuild83/driver/verify.py) computed twice the slot count. The [revised checker](verify.py) uses the launcher's `min(8, 2 * n)`. This is its sole change. Both original attempts passed the one-slot reference, candidate single slot and four-slot checks. They stopped when the command validator reached the eight-slot HTTP option, before comparison of that arm's outputs with the reference. The original [Qwen3 log](raw/bundle83-q3-queue-1.log) and [Granite log](raw/bundle83-granite-queue-1.log) and both original JSON captures are retained. They contribute zero accepted results.

Each admitted result comes from a new execution with a fresh output name. The server, GGUF, launcher scripts, CPU settings, prompts and observer stay fixed. This archive verifies the original refusal with the original checker, then confirms that the revised checker changes precisely the expected argument at index 28 and only in the eight-slot arm. It requires full score and generated-token agreement within the same layout and dispatch. It also compares the complete JSONL output of three real candidate commands to the matching instrumented observations.

## Offline

Use Python 3.11+ with this folder and the adjacent [source package](../rebuild83/build.json). These commands do not start a model.

~~~bash
d=results/desktop/batching/rebuild85
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive85.py"
~~~

Add `--complete` to verify **all 22 automatic profiles** together, once collected. This runs the original archive's full verification and maps the two new queue labels to the two missing automatic profiles without changing the original ledger. Add `--require-restricted` for the two AVX2-restricted queue replays. Use `--require` followed by actual capture names to verify selected coverage. An absent required capture fails the check. The optional `--history .` and `--recreate-fixtures` checks require the full repository. Use `--extract DIR` with a new directory for the original queue files, including both rejections.

## Fresh replay

First follow the [Linux rebuild instructions](../rebuild83/README.md#new-linux-replay) through computing the old and new server SHA-256 values. Keep the same shell. Prepare an independent driver folder below the repository so it can find the public fixtures. These commands leave both archives intact.

~~~bash
d="$PWD/results/desktop/batching/rebuild85"
mkdir -p local-runs
study=$(mktemp -d "$PWD/local-runs/queue-replay.XXXXXX")
cp -R "$d/../rebuild83/driver" "$study/driver"
cp "$d/verify.py" "$study/driver/verify.py"
for model in qwen3-0.6b granite-moe
do
    python3 scripts/fetch_desktop.py "$model"
    for isa in auto avx2
    do
        extra=()
        if [[ "$isa" == avx2 ]]; then extra+=(--avx2); fi
        out="$study/$model-$isa"
        options=("$model" --case queue --window 1 --repo "$new" --prior-repo "$old"
                 --server "$after" --server-sha "$newsha" --prior-server "$before" --prior-sha "$oldsha")
        taskset -c 0,2,4 python3 -BuS "$study/driver/replay.py" run "${options[@]}" "${extra[@]}" \
            --out "$out.json" > "$out.log" 2>&1
        python3 -BS "$study/driver/replay.py" check "${options[@]}" "${extra[@]}" --out "$out.json"
        python3 -BS "$study/driver/audit83.py" "$out.json" --server-sha "$newsha" --prior-sha "$oldsha"
    done
done
~~~

Each queue has eleven natural prompts, 256 positions per slot and repacked weights. Check the reported graph widths before drawing conclusions about simultaneous grouping. None of these correctness runs measures throughput.
