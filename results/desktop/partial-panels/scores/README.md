# Mapped 28–31 token score checks

[Recorded results](summary.md) · [Staged patch](../release.patch.gz) · [Candidate metadata](../source.json) · [File hashes](SHA256SUMS)

The unwrapped `check-desktop-logits` executable runs each case in four new Linux processes. They use b13171 upstream, the previous llmcpu release, the candidate with padding disabled and the same candidate with the selected padding mode enabled. The checker requests CPU-only mapped weights with repacking disabled. Each launch uses three decode and batch threads on CPUs 0, 2 and 4. The batch pool pins each worker. Both pools use the same mask and polling level zero.

Every input token, winning ID and FP32 logit byte in the output stream must match upstream exactly. The native checker rejects nonfinite values. The Python driver checks the stream header, dimensions, replayed IDs and dispatch traces. Each result stores one set of common digests and winning IDs after the four streams have matched in memory. The receipts contain no timings.

| Suite | All-position graph widths | Normal prefix widths | Launches per model and mode | FP32 values per arm |
| --- | --- | --- | ---: | ---: |
| pilot | 28, 31 | — | 8 | 8,964,224 |
| expanded | 11–16, 27–32, 44, 47, 60, 63 | 15, 27–32, 47 | 96 | 81,437,696 |

The pilot repeats two cases from the expanded suite. Separate Q4 modes also repeat the same inputs. Counts above describe one arm of one suite. An `all` case begins with a single context token, then processes the N inputs as one matrix call and requests all N output positions. The `prefix` case processes an N-token prompt with ordinary last-position selection and requests output for each of eight fixed one-token continuations. The checker emits prefix IDs without prefix logits. Teacher-forced continuation compares scores independently of sampling.

The input IDs are embedded in `scores.py`. The shared database-query sequence comes from the final 72 tokens of the published 128-token Q4_0 prompt basis in `results/desktop/q40-split/partial/raw/tails54-3/pp31.json`. Q8_0 all-position cases up through 32 use the input IDs in `results/desktop/q8-tails/raw/q8tails54-main.json`. Longer Q8 controls, all Q4 cases and both models' continuation cases use suffixes of the shared sequence. The extra leading token in all-position tests changes the context relative to earlier last-position experiments.

## Protocol

The candidate source tree is `8dc3c2c0` on parent `16acdd0`. The release patch has SHA-256 `5ed52abc5173e2c8df6bcfb4a860d5d740a9fcdb5d13ae0f1c2881d00dc43664`. The earlier release is `522acd6`. The driver validates 13 source postimages, GGUF byte sizes and hashes, and the historical upstream and previous checker hashes before running. It records the candidate checker hash and requires a distinct executable for each build. Keep the candidate's independent build receipt alongside these records and match `checker_sha256.candidate` to the checker entry in that receipt. Local rebuilds can produce different executable hashes.

Only one family is enabled per test. Q8 mode 1 enables `LLMCPU_Q8_TAIL=1`. Q4 modes 1, 2 and 3 set `LLMCPU_Q40_TAIL` for ordinary projections, the 8960→1536 split projection, or both. At N=28–31 the candidate must report exactly the expected partial or padded markers, including split x2 when enabled. Every other length and every comparison arm must have zero padded markers. The driver also checks the ordinary split groups and unmodified product traces. Trace lines demonstrate branch entry. They do not count panels or measure throughput.

From the repository root, use the pinned binaries, exported candidate source and the two GGUF aliases under `models/`. The following example uses the original capture directories and fresh output names. The source and build directories are local inputs. Offline validation below only requires the published files.

```bash
set -euo pipefail
d=results/desktop/partial-panels/scores
out=local-runs/panel-replay
mkdir "$out"
for tag in q8 q4
do
    model=qwen3-0.6b
    if [ "$tag" = q4 ]; then model=qwen2.5-1.5b-q4-0; fi
    f="$out/pad59-check-pilot-$tag"
    taskset -c 0,2,4 python3 -BuS "$d/scores.py" \
        --repo local-runs/index-check/paired59 --bin-dir build/paired59 \
        --prior-dir build/linux/bin --reference-dir build/upstream/bin \
        --model "$model" --suite pilot --out "$f.json" >"$f.log" 2>&1
    taskset -c 1 python3 -BS "$d/scores.py" --audit "$f.json"
done
```

For the expanded run change `--suite pilot` to `--suite expanded` and use new output names. Q8 defaults to mode 1, Q4 to mode 3. For individual Q4 projections add `--mode 1` or `--mode 2` on separate invocations. Isolated modes use the file suffix `q4-1` or `q4-2`. The results table lists the captures currently available.

## Offline checks

Run these commands from this directory with Python 3.11 or later.

```bash
sha256sum -c SHA256SUMS
python3 -BS test_scores.py
python3 -BS test_verify.py
python3 -BS test_archive.py
python3 -BS archive.py
python3 -BS verify.py raw/*.json
```

The validator checks the receipt digest, exact driver hash, case list, settings, replay IDs, traces and winner hashes. It does not regenerate logits. Reproducing the score comparison requires the GGUF and unwrapped binaries. The fixture tests exercise stream parsing, mode selection and rejected records entirely in memory.

`verify.py` accepts one or more report paths. It pins the candidate executable recorded at build time and the capture driver. It checks matching input and score digests, winners and baseline traces for all overlapping cases, including those shared by different Q4 modes, then prints the counts by suite. Pilot and expanded rows share two cases per model.

`archive.py` checks [the staged patch](../release.patch.gz) and [source manifest](../source.json), validates the JSON and companion console output, recreates the results table in memory and checks the published file hashes. Use `--complete` to require both pilot and expanded suites for Q8 mode 1 and Q4 mode 3. Optional `--source DIR` and `--build DIR` also check the private candidate source and original build receipt directory. To append fresh evidence for this exact build, pass `--add` followed by complete JSON paths with matching `.log` files alongside them. A conflicting filename, changed source, mismatched transcript or inconsistent overlap fails validation.
