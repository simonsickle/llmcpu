# GPT-OSS output through the ordinary launcher

[Results](summary.md) · [Command and output receipts](manifest.json) · [Scored runs](../answers/README.md)

These checks use three arithmetic questions with a shared fictional directory, one 2,048-token slot, three CPU threads and mapped GPT-OSS 20B MXFP4 weights. Each profile is run with prefix recomputation and reuse. Ordinary chat has a 96-token budget. The short control stops ordinary chat after four tokens and requires a null response with limit status. The final control uses the explicit `--answer-only` continuation, which changes the prompt.

The [driver](driver/replay.py) launches `scripts/batch_prompts.py` in a fresh process without the score observer. It checks the model, executable and scripts, requires exit code zero and empty stderr, and compares all three JSON Lines byte for byte. Only a single PASS line containing the input, output and server digests is saved. The [offline checker](archive.py) preserves that line unchanged and reconstructs output sizes, statuses and per-line digests from the corresponding [score records](../answers/summary.md). No intermediate text, native diagnostics or generated streams are archived here.

The ordinary command leaves CPU feature selection to the launcher. The kernel and score observations belong to the separate scored runs. These checks establish output agreement on this fixture only. They provide no timing or general quality measurement.

## Verify offline

From the repository root with Python 3.11 or newer, run the following commands.

~~~bash
d=results/desktop/batching/prefix-blocks/gpt-oss/answer-cli
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py" --complete
~~~

Without `--complete`, the checker accepts a partial archive and reports coverage. The collector takes `--add` followed by original `chat83-cli-PROFILE-POLICY.log` paths. It rejects any extra output, an unverified score profile, or an existing name.

## Repeat on Linux

Use the [score study build steps](../answers/README.md#live-replay) through the `model=` assignment, including its [release patch](../answers/release.patch.gz). Keep the same shell and use a clean checkout containing these studies. The exact [script map](driver/contract.py) is next to the driver so the original import works without a private workspace. The following commands write new receipts into the temporary build directory. A rebuild can have a different executable hash.

~~~bash
cli="$d/../answer-cli"
for profile in chat short final
do
    for mode in recompute reuse
    do
        taskset -c 0,2,4 python3 -BuS "$cli/driver/replay.py" \
            --profile "$profile" --mode "$mode" --repo "$work" --overlay "$work" \
            --server "$server" --server-sha "$pin" --model "$model" \
            >"$work/chat83-cli-$profile-$mode.log" 2>&1
    done
done
~~~

Compare the stdin and stdout hashes to the corresponding original console lines. The collector admits the recorded executable digest only.
