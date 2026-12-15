# Can vocabulary setup hide output projection reads?

A full-vocabulary CPU decoder needs the output matrix even when only a few experts fire. The loader already knows the file offsets when it starts building the tokenizer. Can the OS use that interval to fetch useful pages?

[STBLarge, §4.2 and 5.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) motivated the bounded scheduling test. This Linux CPU experiment uses `posix_fadvise` on a single original GGUF. It leaves expert selection, tensor arithmetic and AVX-512 kernels alone. The [runtime patch](pilot.patch) belongs in a separate experiment build. The normal runtime has no such switch.

## Granite results

**Starting the read before vocabulary setup did not give a consistent advantage.** In [36 cold launches](findings.md), the early hint beat the same read after vocabulary setup in one of six pairs with ordinary mapping and two of six with the layer reader. Median paired ratios for launch to the first completed reply were 0.854× and 0.903× respectively. Against no output hint, the early read won three of six and four of six pairs. Its median advantage reversed between launch orders on both readers. These results are for a short prompt with eight generated tokens on an AMD EPYC 9V74 Linux VM.

We ran all six orders of the three policies once per reader, starting each process with zero GGUF pages resident. The process then served a repeat. The control issued no hints for the output projection. Both enabled settings requested the same 41,290,200 bytes. Every score check matched, including the 22,414,680 scores per arm at 456 positions and the separate 589,860 singleton scores. The full-position checks did not evict the file. The [per-launch medians and order breakdown](findings.md#does-launch-order-matter) include setup, first-request time, warm replies, process reads and major faults.

## Historical score checks

The [mapped](legacy/mapped.json) and [layer reader](legacy/stream-gguf.json) records each cover one set of three Granite launches with zero model pages resident immediately before each launch. Every arm matched the input, prefix, top IDs and all **589,860 FP32 scores** over 12 singleton positions. Each enabled arm requested 41,290,200 bytes. Every layer-reader arm recorded 13 graphs including the prefix and 182,845,440 selected expert bytes per graph. Neither record contains timings.

The historical checker came from a development build containing other experiments. Its launcher used `LLMCPU_EARLY_HEAD` and saved aggregate hint bytes. The isolated patch below uses `LLMCPU_HEAD_PREFETCH`, logs offsets and submission times, and requires an explicit control marker. [The reference manifest](references.json) keeps the original binary and launcher hashes separate. Historical scores serve as a numerical reference only. Timing requires fresh score evidence from the isolated build.

## What changes

| Model | Output matrix | Range requested by each enabled arm | Calls |
| --- | --- | --- | ---: |
| Granite 3.0 1B A400M Q4_K_M | Tied Q6_K token embedding, 1,024 × 49,155 | Entire 41,290,200 bytes | 20 |
| GPT-OSS 20B MXFP4 | Separate Q8_0 head, 2,880 × 201,088 | Final 128 MiB of 615,329,280 bytes, with the start rounded up to a page | 64 |

- `off` checks the file and range before vocabulary loading, then skips the advice loop.
- `early` submits the range immediately before vocabulary loading.
- `late` submits the same range immediately afterward. Both happen before normal tensor loading.

Each request covers at most 2 MiB. The loader uses its open file descriptor. The test requires CPU mmap, 4 KiB pages, known file sizes, validated matrix bounds and sufficient free pages according to `sysconf`. That estimate can miss container limits. Unsupported configurations or advice errors invalidate the trial. A successful hint counts logical bytes requested. Kernel completion, cache residency afterward and physical traffic remain unknown.

Run each layout separately. `mapped` uses ordinary mappings. `stream-gguf` keeps the [existing layer reader](../../read-ahead.md) and its ordinary dense-tensor behavior. Overlap with those hints is possible. No route prediction, packs, model conversion or new worker threads are involved.

## Check offline

From the repository root with Python 3.11 or newer, these commands require no server, model or network.

~~~sh
P="$PWD/results/desktop/read-ahead/projection"
python3 -BS "$P/audit.py"
python3 -BS "$P/test_protocol.py"
~~~

The audit checks the historical files, patch and manifests. The tests use synthetic traces to exercise rotations, range arithmetic and failure cases. Fresh archives additionally support `python3 -BS "$P/archive.py"` to reconstruct all journals, compare the published raw-file hashes and recalculate the tables.

## Reproduce the isolated experiment

Use Linux x86-64 with AVX-512 VNNI and logical CPUs 0, 2 and 4 available. The [source manifest](source.json) pins the base revision and selected inputs. Starting at the repository root in Bash, create a separate checkout with enough space for the build and selected GGUF.

~~~bash
set -euo pipefail
P="$PWD/results/desktop/read-ahead/projection"
WORK=$(mktemp -d)
SRC="$WORK/src"
BIN="$SRC/build/linux/bin"
OUT="$WORK/reports"
mkdir "$OUT"
git clone --no-checkout "$PWD" "$SRC"
git -C "$SRC" checkout --detach 800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da
python3 -BS "$P/audit.py" --repo "$SRC"
git -C "$SRC" apply --check "$P/pilot.patch"
git -C "$SRC" apply "$P/pilot.patch"
python3 -BS "$P/audit.py" --repo "$SRC" --patched
"$SRC/scripts/build_desktop.sh"
~~~

Close every other reader of the chosen model before using `--drop-gguf`. The [file guard](../../../../scripts/bench_gguf_reads.py) verifies the pinned SHA-256, file identity, size, owner and single link. It takes an advisory lock and evicts pages only for that file. The runner requires zero resident pages just before each cold launch. Device and host caches can remain warm. Omitting the option retains pages, including those brought in by hashing.

~~~bash
model=granite-moe
weights=mapped
python3 "$SRC/scripts/fetch_desktop.py" "$model"
name="$OUT/$model-$weights"
trial=(taskset -c 0,2,4 python3 -Bu "$P/run.py" "$model" --repo "$SRC" --bin-dir "$BIN" --weights "$weights")
"${trial[@]}" --scores decode --drop-gguf --out "$name-decode.json"
"${trial[@]}" --scores full --out "$name-full.json"
"${trial[@]}" --proof "$name-decode.json" --prompt tiny --rounds 6 --drop-gguf --out "$name-tiny.json"
python3 -BS "$P/audit.py" --proof "$name-decode.json" "$name-decode.json" "$name-full.json" "$name-tiny.json"
~~~

Repeat the second block with `weights=stream-gguf` or `model=gpt-oss-20b`. Use fresh report names for other prompts (`short` and `code`), 12-round confirmations or no-drop controls. Keep every `.json.rows` launch journal. Failed and partial sets cannot be combined.

For a fresh set of tables, use a copy of the tools in an empty directory. Include the decode proof and original journals alongside each timing file. All input reports must use the same checker and server pair.

~~~bash
REPLAY="$WORK/analysis"
mkdir "$REPLAY"
cp -R "$P/legacy" "$P/"*.py "$P/source.json" "$P/references.json" "$P/pilot.patch" "$REPLAY/"
python3 -BS "$REPLAY/archive.py" --collect "$OUT"/*.json
python3 -BS "$REPLAY/archive.py"
~~~

Open `$REPLAY/findings.md` for the tables. The archive retains the complete reports and their SHA-256 hashes under `raw/` and `SHA256SUMS`.

## How to interpret a trial

The decode fixture checks a one-token prefix followed by 12 Granite or [16 GPT-OSS](../oss-active.json) singleton positions. The 456-position fixture checks [22,414,680 Granite](../../mapped-q4/mapped-granite-moe.json) or [91,696,128 GPT-OSS](../oss-full.json) FP32 scores. These tests cover fixed inputs. Timings separately compare delivered token IDs, client IDs and selected expert byte counts across arms and repeats.

Each six-round block uses all six launch orders. Every launch starts a fresh server with three workers, a 2,048-token context and prompt caching disabled. It answers the same prompt twice with eight greedy tokens each and EOS suppressed. Time to first token starts at server launch. Completion ends after the first response, before shutdown. Per-request times, OS counters and advice submission time are separate diagnostics.

Use the median of within-round control time divided by trial time. A ratio above one favors the trial. Compare early with both off and late, check each launch order and examine no-drop and repeat costs. An advantage shared by early and late can come from coverage alone. These are local CPU latency measurements when run. They cannot establish a GPU comparison or sustained generation throughput.
