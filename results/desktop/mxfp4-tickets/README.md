# MXFP4 row scheduling on three CPU workers

How much of a routed projection’s time changes when workers pull larger groups of output rows from the same queue? [The measurements](findings.md) compare the existing Linux CPU backend at six settings. The graph uses GPT-OSS 20B dimensions and **synthetic weights and activations**. The observed cases replay expert membership from a separate model run. None of the graph times measure a complete model, generated tokens, SSD traffic or a GPU.

Start with the **0 versus 64** comparison. It changes the queue and how often shared inputs are prepared. For the effect of row count within the global queue, compare **160, 320, 480 and 960 against 64**. The [CSV](comparisons.csv) shows every round and both relative orders. Each reference is measured in the same process and round as its candidate.

**The observed pairs combine two singleton decodes.** The [real-model controls](routes/README.md) replay the same 64 inputs in contiguous pairs. Ordinary grouping changed 62 of 64 score rows, two greedy winners and expert counts in 53 of 768 layer pairs. Stock and optimized grouping agreed with each other. With ordered verification (`LLMCPU_STABLE=15`), all 12,869,632 FP32 values, winners and layer-wise expert counts matched singleton execution. The graph test reuses only membership. Across eight selected pairs and 24 layers, 20 layer pairs shared no experts, 43 shared one, 61 shared two, 49 shared three and 19 shared four.

For model-level results, see the [full-model replay](model/README.md), [router precision checks](orders/README.md) and [live requests](requests/README.md). Each measures a different part of the proposal and verification process.

## What changes

The [production selector](../../../src/desktop/matrix.cpp) returns zero by default for one and two inputs. Zero keeps GGML’s per-expert queue. The observed preparation counts correspond to 64 rows per call for an expert selected once and 16 for a shared expert. Every positive setting uses the same [global queue](../../../src/desktop/raw_tasks.inc). Each worker gets an initial task and takes further tasks from one counter. The workers traverse active expert IDs in ascending order. A task owns a contiguous strip inside one expert with all of its selected inputs. Three workers and at least four active experts leave the requested widths below the [partition cap](../../../src/desktop/rows.h). All divide 2,880 exactly.

One activation panel is prepared per task. A shared expert prepares both inputs together. In `pair3`, 48 layer/expert combinations are used once and 72 twice. After counting gate, up and down, the default prepares 6,480 single-input panels and 38,880 two-input panels per graph. Explicit 64 leaves the first count unchanged and lowers the second to 9,720. Larger widths further reduce repeated preparation and queue operations, but offer fewer opportunities to balance work. The timing cannot separate those effects.

## Inputs and order

- Each graph has 24 layers of three independent `ggml_mul_mat_id` products with 32 MXFP4 experts of size 2,880 × 2,880. Each input selects four experts per layer. Gate and up reuse one activation vector per input. Down has one per selected rank. The projections do not feed one another.
- A private anonymous mapping reserves 72 separate banks, 10,152,345,600 virtual bytes. Only the expert matrices in each layer’s union receive synthetic data. One matrix occupies 4,406,400 bytes. Graph repetitions revisit these addresses. Logical matrix payload and panel counts do not measure cache misses or transferred bytes.
- Masks are eight lower-case hex digits. Bit `e` selects expert `e`. `single` uses IDs 0–3 and a zero second mask. For `pairS` the first input begins with IDs 0–3. The second starts with the first `S` IDs plus consecutive IDs from 4 until it has four. `first` keeps this placement, `last` rotates both masks by `8−2S` bits and `rotate` rotates both by the zero-based layer number. Rotation wraps within the lowest `8−S` bits. For three shared experts the first masks are `0000000f/00000017` and the last masks are `0000001d/0000001e`. The separate untimed probe repeats `pair3` with the first placement.
- Observed cases take adjacent steps `s` and `s+1` for `s` in 0, 8, 16, 24, 32, 40, 48 and 56 from `routes/database.json`. They retain layer order, sparse IDs and overlap. The graph sorts each input’s four set bits, then assigns rank `r` the entry at `(r + 3 × layer + input) mod 4`, all zero-based. This deterministic assignment also applies to synthetic masks. The original router’s score ranking, activation vectors and intervening transformer operations are absent. The [summary](summary.json) lists each layer’s multiplicities in ascending active-ID order. Each digit gives the number of inputs using that expert.
- The two repeatable activation sets use seeds `0x5152` and `0x5153`. Every scheduled width sees the same two sets and the same matrices within its case. A sweep repeats those values across warm-ups, samples and rounds. This is a paired schedule test with correlated observations.

## What the timer covers

The [generated source](widths.cpp) times `ggml_graph_compute` only. The three workers are pinned individually to CPUs 0, 2 and 4. The linker wrapper that selects the schedule and checks worker affinity once per worker per graph remains inside the timer for every width. The measured default returns zero through this same wrapper. Separate audit calls also check the real selector. Graph construction, initialization, reference generation, input refill, output clearing, post-run comparison and process startup are outside timing.

A separate `probe` executable wraps the panel preparation function. It checks each width in both directions and both activation variants, counting 216 schedule calls per graph. The `sweep` executable omits that panel wrapper. It runs six audit graphs at the start and six at the end. Every width in every round gets two discarded warm-ups and four measured executions alternating the two variants. This yields 24 probe graphs and 228 sweep graphs per timed report. Every graph is compared byte-for-byte against GGML’s Q8_0 quantization and MXFP4 row dot reference for that activation set. These are projection outputs, with 829,440 FP32 values per input per graph.

All six widths run in one sweep process. The first round uses `0, 64, 960, 160, 480, 320`. Each later round advances each entry by one position in the sorted width list, wrapping at 960. Each width occurs once in each position. Every ordered adjacent pair occurs once, and each reference precedes each candidate in three rounds. Use the median of the four samples for a round, then the median of six paired time ratios. The [order split](comparisons.csv) and [raw nanoseconds](samples.csv) expose unstable cases. These are descriptive comparisons. No width was selected on an independent validation set.

## Check offline

The first attempts at rotating cases `pair1` and `pair2` and observed steps 24 through 56 stopped at the build check before timing. Another build had replaced the static CPU library. We rebuilt the original dispatch object and restored it in a separate copy of the archive. The recovered library matched the recorded SHA-256 (`c29bb2b1f7e7cd9fbb7174f954e18efb777fe593421c7f80ae4bdb60259fca71`). All pinned build inputs passed again. The reruns used the original, unchanged probe and sweep executables.

Use Python 3.11 or newer. The archive includes the [frozen graph oracle](oracle/graph.cpp) from the [earlier VBMI study](../mxfp4-vbmi/graphs/graph.cpp). [build.json](build.json) pins the base revisions, original harness, generated graph, three linked GGML archives and both executables. The [independent check](evidence.py) regenerates the graph, reconstructs every mask and panel count, verifies recorded dispatch and launch order, and recomputes the summaries. It also runs the original launcher’s validator. These checks use saved records. They require no model or native code.

~~~sh
P="$PWD/results/desktop/mxfp4-tickets"
python3 -BS "$P/test_measure.py"
python3 -BS "$P/test_archive.py"
python3 -BS "$P/archive.py"
(cd "$P" && sha256sum -c SHA256SUMS)
~~~

Add `--complete` to `archive.py` to require all 17 named reports. The historical observed runs also require the exact route file. Its SHA-256 appears in every observed report and the summary. The route packet has its own validation instructions in `routes/README.md`.

## Rebuild on Linux

From the repository root in Bash, keep `P` on the checkout containing the evidence. Use a separate checkout for the original CPU runtime. Use a Linux x86-64 machine with AVX-512 VNNI, CPUs 0, 2 and 4 available, adequate virtual address space and room for up to 2,538,086,400 initialized expert bytes plus the graph and process. No GGUF download is needed to replay saved masks.

~~~bash
set -euo pipefail
P="$PWD/results/desktop/mxfp4-tickets"
WORK=$(mktemp -d)
SRC="$WORK/src"
OUT="$WORK/reports"
BIN="$WORK/bin"
mkdir "$OUT"
git clone --no-checkout "$PWD" "$SRC"
git -C "$SRC" checkout --detach 567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a
"$SRC/scripts/build_desktop.sh"
cd "$SRC"
bash "$P/build.sh" "$P/oracle/graph.cpp" "$BIN"
cmp "$P/widths.cpp" "$BIN/widths.cpp"
bench=(taskset -c 0,2,4 python3 -BuS "$P/measure.py" --base "$P/oracle/graph.cpp" --bin "$BIN" --rounds 6 --reps 4)
"${bench[@]}" --case pair3 --probe --out "$OUT/tickets53-probe.json"
for key in single pair3 pair3-last pair3-rotate pair0 pair4 pair1-rotate pair2-rotate
do
    case "$key" in
        *-*) order=${key#*-} ;;
        *)   order=first ;;
    esac
    "${bench[@]}" --case "${key%%-*}" --order "$order" --out "$OUT/tickets53-$key.json"
done
python3 -BS "$P/measure.py" --audit "$OUT"/*.json
~~~

With the original trace, run the eight adjacent-pair cases in the same shell.

~~~bash
for step in 0 8 16 24 32 40 48 56
do
    "${bench[@]}" --routes "$P/routes/database.json" --step "$step" --out "$OUT/tickets53-observed$step.json"
done
python3 -BS "$P/measure.py" --routes "$P/routes/database.json" --audit "$OUT"/*.json
~~~

The build can produce different binary digests on another toolchain. `measure.py --audit` checks a new run against its own build. `archive.py` is for the recorded build only. To add original reports incrementally, use `--collect FILE...` or `--import-dir DIR` with canonical filenames. It validates all reports before copying, keeps the original JSON bytes, refuses to replace a report and reconstructs the tables and checksums. A partial archive names every missing case.
