# Replaying the combined CPU launcher

[Results](summary.md) · [Capture ledger](captures.jsonl) · [Build and source hashes](build.json) · [Input fixtures](fixtures.json)

These checks answer two questions. Does the new launcher preserve the prior CPU server's generated IDs and every pre-sampling FP32 score? Does a separate run of the actual command produce the same JSON Lines output as its instrumented counterpart?

The [two-question check](raw/bundle83-smoke.log) uses the first two short directory prompts. They have 225 and 224 input tokens. The prior server and the complete-block setting evaluated 449 positions each. The partial setting evaluated 289, including a 160-token cache hit. All three arms agreed on 911,616 FP32 values across six generated positions. These figures count evaluated tokens and matching scores. This experiment records no speed measurements.

## What ran

The comparison uses Linux CPUs 0, 2 and 4 with three workers and CPU-only execution. Automatic and restricted dispatch have separate controls. A restricted run sets both LLMCPU_AVX512 and LLMCPU_VNNI to zero. The executable, GGUF and launcher helpers are checked before and after the launches. The [driver](driver/replay.py) copies only verified script bytes into temporary directories and links the intended server and model. The process loads its ordinary bundled runtime. Each observed candidate command starts another uninstrumented launcher with the same inputs and options. Both must exit cleanly and produce byte-identical stdout. Candidate processes inherit invalid prefix selectors and a KV tuning switch to check that independent queues isolate these settings.

The [observer](driver/observe.py) enters the launcher through its normal argument parser. It adds diagnostic settings at server startup and requests token IDs for validation. It checks server identity and CPU placement, available slot markers, tokenized prompt arrays, commands, sampling settings, cache counts, output ownership, stop state and delivery. Every prediction includes a full-vocabulary FP32 row hash, beginning with the first prediction at the final prompt position. Parallel requests are associated by slot and input ordinal. The global delivery stream for a parallel run is checked as a multiset because events from different slots can interleave. The verifier compares the complete ordered generated ID digest for each individual request.

For ordinary prefix cases the production control uses recomputation. Short queues use one prior slot with the same weight layout as the candidate. The prior launcher does not accept the extended contexts or GPT-OSS modes. For those cases the new launcher first provides the exact input IDs. The prior binary then evaluates those arrays directly with caching disabled and the same context, batch size, weights and worker settings. The combined launcher also runs its recompute and reuse arms. A matching response can still be incorrect. Generated text, private diagnostics and model binaries are excluded from this archive.

## Reading the cases

The table identifies admitted captures. The [22 preflight profiles](fixtures.json) describe possible inputs. A fixture alone provides no model evidence.

| Case | Input and control |
| --- | --- |
| smoke, raw, chat, fields | [Qwen3 directory questions](../prefix-blocks/partial/qwen/cli/README.md). Width 1 keeps the original order. Widths 8 and 9 interleave the two documents. The short pilot uses two requests and a three-ID budget. |
| window | [Eight interleaved requests](../prefix-blocks/window/commands/README.md). Width 8 is a complete window. Width 9 exercises an early end of input. The protected order restricts work before reply two. Partial credit keeps the fixed endpoints. |
| queue | [Short independent chats](../eight/release/README.md) at 256 positions with repacked weights. Slot counts can change without changing answers. See the actual graph widths in the JSON. Eight configured slots do not guarantee eight simultaneous decode rows. |
| long4096, long8192 | [Long directories](../prefix-blocks/long/requests/README.md) with mapped weights and complete blocks. Only Qwen3 accepts 8,192. |
| directory, final | [GPT-OSS](../prefix-blocks/gpt-oss/integrated/README.md) with mapped weights. The directory case uses raw completions. The explicit answer-only case repeats the same ID and expects 482 and a capped null result. Neither case verifies ordinary chat filtering in isolation. |

## Verify without a model

Use Python 3.11 or newer. The first two commands need only this directory. They verify every original byte digest, regenerate the console logs and table, check command arguments against source pins, reconstruct the CPU dispatch and service constraints, and compare per-request scores. The ledger is append-only. Each entry hashes the previous complete line, including its final newline. The independent SHA256SUMS inventory covers the ledger and compressed evidence. Use --only NAME for one capture, --require NAME … for specific labels and --complete only to require all 22 automatic profiles.

~~~bash
d=results/desktop/batching/rebuild83
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py"
~~~

In a full SHA-256 Git checkout, optionally reconstruct both staged Git trees from the base commit, compare the original production files and regenerate the input streams. None of these steps writes Git objects. Extract to a fresh directory to recover the original JSON and log bytes.

~~~bash
python3 -BS "$d/archive.py" --history . --recreate-fixtures
work=$(mktemp -d)
python3 -BS "$d/archive.py" --only bundle83-smoke --extract "$work/capture"
python3 -BS "$d/driver/audit83.py" "$work/capture/bundle83-smoke.json" \
    --server-sha dba980426bf9ea3aeba0930abbb4a97bb899dad6e189789e3ef53c2bf306b513 --mutations
~~~

## Source identities

The [native changes](source/native.patch.gz) were staged over [7e42bad](https://github.com/simonsickle/llmcpu/commit/7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd). The [subsequent chat change](source/chat.patch.gz) modifies two Python scripts and two Python tests. The native sources are identical between stages. The [combined release patch](source/release.patch.gz) is verified against both the authored and staged paths using [exact preimages](source/preimages.json.gz). The control uses the launcher and kernel files of [3a4a11c](https://github.com/simonsickle/llmcpu/commit/3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474). Its relink produced the same binary digest as the retained executable.

The [native build script](source/build.sh.gz), [launcher staging script](source/stage.sh.gz) and [logs](source/receipts.json.gz) document the original incremental build. Those scripts use local staging paths. For a standalone rebuild use the commands below. A new build can have a different binary digest. Retain new reports separately.

## New Linux replay

Use the [desktop build prerequisites](../../../../DESKTOP.md#linux-x86-64), with the source history, enough storage for two builds and access to the selected GGUF. Run from the repository root. The example creates fresh directories and downloads Qwen3 0.6B if necessary.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/batching/rebuild83"
work=$(mktemp -d)
old="$work/production"
new="$work/release"
mkdir "$old" "$new"
git archive 3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474 | tar -x -C "$old"
git archive 7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd | tar -x -C "$new"
gzip -dc "$d/source/release.patch.gz" > "$work/release.patch"
(cd "$new" && git apply --check "$work/release.patch" && git apply "$work/release.patch")
python3 -BS "$d/archive.py" --prior "$old" --bundle "$new"
(cd "$old" && bash scripts/build_desktop.sh)
(cd "$new" && bash scripts/build_desktop.sh)
python3 scripts/fetch_desktop.py qwen3-0.6b
before="$old/build/linux/bin/llama-server"
after="$new/build/linux/bin/llama-server"
oldsha=$(sha256sum "$before" | cut -d' ' -f1)
newsha=$(sha256sum "$after" | cut -d' ' -f1)
export TMPDIR=/dev/shm PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
opts=(qwen3-0.6b --case smoke --repo "$new" --prior-repo "$old"
      --server "$after" --server-sha "$newsha" --prior-server "$before" --prior-sha "$oldsha")
python3 -BS "$d/driver/replay.py" preflight "${opts[@]}"
taskset -c 0,2,4 python3 -BuS "$d/driver/replay.py" run "${opts[@]}" \
    --out "$work/pilot.json" >"$work/pilot.log" 2>&1
python3 -BS "$d/driver/replay.py" check "${opts[@]}" --out "$work/pilot.json"
python3 -BS "$d/driver/audit83.py" "$work/pilot.json" --log "$work/pilot.log" \
    --server-sha "$newsha" --prior-sha "$oldsha"
~~~

Change the model, case and --window together to match another profile. Add --avx2 to both capture and check for the restricted mode. Use --model for a verified local GGUF with the expected filename. The two original server digests remain fixed in the historical archive.
