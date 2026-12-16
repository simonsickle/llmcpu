# Qwen3 prefix planning at end of input

[New results](summary.md) · [Original trial and source identities](correction.json) · [Capture ledger](captures.jsonl)

The [original eight-question run](raw/bundle83-q3-window-9.log) reproduced the same responses, generated IDs and FP32 score hashes in all three modes. It still failed a performance safeguard. The block planner evaluated **3,332** prompt IDs. The partial planner evaluated **3,588** because it kept the final request in place after the input had ended. Fresh evaluation required **8,708**. The [rejected capture](raw/bundle83-q3-window-9.rejected.json.gz) remains excluded from all accepted totals.

When a window fills, keeping its endpoints protects reuse across successive windows. With eight requests and a window of nine, the launcher sees the end of input. Either planner can then move the final request into its group. The [launcher change](source/overlay.patch.gz) lets the existing end-of-input planner use partial-tile credits. It leaves full windows, the server and the credit rules unchanged.

## What is checked

Each new job compares Qwen3 0.6B Q8_0 on the prior server with two modes of the combined launcher, first complete blocks and then partial tiles. Each uses mapped weights, one 2,048-token slot, three workers on logical CPUs 0, 2 and 4, and identical prompt IDs. Automatic dispatch and an explicit AVX2 restriction have separate reference runs. Each candidate mode also runs the ordinary CLI and must reproduce its entire instrumented JSON Lines output.

The [independent check](driver/contract.py) examines all 720 middle permutations with both endpoints fixed. Among the 5,040 possible orders with only the first request fixed, it admits no new predecessor of the second request beyond those required by every best fixed-endpoint order. It maximizes the mode's own eligible credit, then compares ordered delivery ranks and request ordinals. The [original score checker](../rebuild83/driver/verify.py) still requires partial evaluation to use no more prompt IDs than blocks, with a strict improvement on the raw, chat and fields fixtures. The reported counts measure prompt work. These checks supply no elapsed-time or throughput comparison.

## Verify offline

Keep [rebuild83](../rebuild83/README.md), [rebuild85](../rebuild85/README.md) and this directory together. From the repository root with Python 3.11 or newer, run the following commands.

~~~bash
d=results/desktop/batching/rebuild89
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive89.py"
~~~

The default check reconstructs the original rejection and verifies all local captures. Add `--complete` to check every capture in the three archives and require all 22 automatic profiles. Only fresh window, raw, chat and fields results count toward the four Qwen3 short-tail profiles. Earlier successful records remain verified. The two corrected queue profiles come from rebuild85. This combined check spans compatible launcher revisions.

Use `--require-restricted` to require all four restricted tails and `--require` followed by exact capture names for additional controls. Use `--history .` in a SHA-256 checkout to reconstruct the staged trees, `--recreate-fixtures` to regenerate public request streams and `--extract DIR` for the original JSON and console bytes. The [full patch](source/release.patch.gz) and the earlier release plus the incremental patch must reconstruct identical files. The [staging receipt](source/prep.log) records 385 Python tests with four skips and 342 exported files checked.

## Repeat on Linux

Follow the [earlier build instructions](../rebuild83/README.md#new-linux-replay) through the environment export, including both builds and computing their SHA-256 values. Keep the same shell. The following commands apply the incremental edit to the temporary source, assemble the original driver with the two updated files, and write fresh observations outside the archive.

~~~bash
tailstudy="$d/../rebuild89"
gzip -dc "$tailstudy/source/overlay.patch.gz" | (cd "$new" && git apply -)
python3 -BS "$tailstudy/archive89.py" --bundle "$new"
mkdir -p local-runs
run=$(mktemp -d "$PWD/local-runs/tail-replay.XXXXXX")
cp -R "$d/driver" "$run/driver"
cp "$tailstudy"/driver/{contract,replay}.py "$run/driver/"
for profile in window raw chat fields
do
    for mode in auto avx2
    do
        extra=()
        if [[ "$mode" == avx2 ]]; then extra+=(--avx2); fi
        out="$run/$profile-$mode"
        opts=(qwen3-0.6b --case "$profile" --window 9 --repo "$new" --prior-repo "$old"
              --server "$after" --server-sha "$newsha" --prior-server "$before" --prior-sha "$oldsha")
        taskset -c 0,2,4 python3 -BuS "$run/driver/replay.py" run "${opts[@]}" "${extra[@]}" \
            --out "$out.json" >"$out.log" 2>&1
        python3 -BS "$run/driver/audit83.py" "$out.json" --server-sha "$newsha" --prior-sha "$oldsha"
    done
done
~~~

A new toolchain or path can produce a different executable hash. The historical archive admits the original binaries only.
