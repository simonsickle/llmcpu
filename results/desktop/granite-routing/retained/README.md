# Keeping a K=512 Q8_K input in registers

The [16-step runs](table.md) showed little benefit from keeping the activation in registers. The median paired wall ratios were **1.0056× with mapped weights** and **1.0067× with repacked weights**, with 7 wins in 12 pairs each. The median absolute deviations, 0.0554 and 0.0452, exceeded the observed changes. When the new arm went first with repacked weights it slowed down to 0.9715×. This evidence leaves the ordinary kernel in place.

Both layouts matched their [independent controls](../README.md) at all 16 positions. The archive also includes two four-step launch checks. Across the four reports, the profiler compared 41,290,200 FP32 values, counting repeated checks of the same continuation. The test used a single database-log prompt on an AMD EPYC 9V74 Linux VM and three workers pinned to guest CPUs 0, 2 and 4. It provides no application-level latency estimate.

This experiment changes the row dot used in one part of Granite 3.0 1B A400M Q4_K_M. It targets the 12 Q6_K feed-forward down projections during **single-token** CPU evaluation. The other 12 down projections use Q4_K. Existing GGML decides which experts to use, quantizes their inputs, assigns strips to workers and scales the results. The [separate scheduler experiment](../README.md) evaluates a different work distribution across experts.

## Kernel

A 512-element input consists of two 292-byte Q8_K blocks. The [assembly](q6fixed.inc) loads each block’s 256 activation bytes into four 512-bit registers. Two 256-bit registers hold the group sums and two hold replicated FP32 activation scales. The entire input, including its zero-point correction data, remains live across the strip. The production kernel loads the same input for each output row. The weight layout is unchanged, with two 210-byte Q6_K blocks per row.

The high two bits from each packed weight byte need two different shifts per 32-value group. For a pair of groups the kernel rotates each dword left by four or two and extracts either bits 4–5 or 0–1 of each byte. The low nibble of the weight is merged directly with the first pair. The second pair is merged with the high nibble, then rotated right by four. This restores bits that crossed a byte boundary. The [offline tests](test_retained.py) check all 65,536 pairs of packed bytes at each byte position, including the dword boundary and both ternary instructions.

The unsigned six-bit codes multiply signed activation bytes. Two products have magnitude at most 16,128, so VPMADDUBSW cannot saturate. Signed scale words enter VPMADDWD and VPDPWSSD. The 32-bit integer partials fold into the original eight lanes and subtract the per-lane correction using the input sums. The two FP32 block FMAs run in order. Four different output rows share GGML’s original `(4+4), (2+2), (1+1)` reduction tree. A strip with one to three remaining rows uses the CPU’s ordinary GGML vector dot for those rows.

The [gate](gate.hpp) requires K=512, a 420-byte row stride, one input, at least four rows, non-null descriptors, AVX-512 with VNNI and the explicit `LLMCPU_Q6_RETAIN=1` setting. This switch is local to the test executables. The production build has no new runtime setting. The Windows and Linux calling sequences use the macros from the pinned assembly sources. XMM6 through XMM15 are saved on Win64. No caller-visible output is touched on a declined gate.

## Measurement

[The profile](pilot.inc) creates a fresh mapped model and one strict thread pool in each process. The repack option changes how some other weights are stored. The selected Q6_K expert matrices stay row-major. Compare each layout with its own baseline. A single 128-token prompt is processed once outside the trials. The first unmodified pass provides a greedy 16-token input history plus the following prediction. Later trials rewind only the suffix, read the same 16 inputs, and compare all 49,155 FP32 values per step byte for byte, outside the timed interval. The additional predicted token is a check on the final row. No EOS stop is used. The comparison concerns warm model computation with known continuations. It excludes file setup, prefill, text delivery and sampling.

[The link wrappers](wrap.inc) call through to the normal direct-expert and row gates. Only 64-row singleton Q6_K chunks of width 512 and pitch 420 can be admitted by the new arm. Each token visits 12 projections × 8 experts × 16 chunks = 1,536 checks, covering 98,304 output rows. The candidate warm-up also checks the selected expert’s weight address, destination rank, and disjoint worker coverage of every strip after every decode. The timed samples keep lightweight counters. The candidate arm also pays the cost of building one row descriptor per strip and checking the wrapper’s admission conditions. The model file, scheduler, thread count and existing graph stay fixed.

Measured pairs alternate ABBA and BAAB groups. The timer covers `llama_process` through synchronization for each step. Wall time and process CPU time are summed over the steps. Runqueue counters include some work outside those intervals. Ratios above one favor the retained input. A matching independent continuation report can be passed to `check` as `--reference FILE`. It must have the same weights digest, layout, prompt, step count, greedy IDs and full score digests. No synthetic model run is emitted by the offline tests.

## Verify the archived results

From the repository root with Python 3.11 or later, the following checks need neither model weights nor a compiler. The [archive verifier](results.py) pins the original JSON bytes, regenerates console transcripts and tables, checks the coverage counters and recomputes the paired statistics. Each report is checked against its matching [routing control](../raw/) for the same model, layout, static library hashes, observed kernel markers, prompt, greedy IDs, prefill and continuation score digests. The tools cannot reconstruct the full score arrays from those digests.

~~~bash
d=results/desktop/granite-routing/retained
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/results.py" --complete
python3 -BS "$d/test_results.py"
python3 -BS "$d/test_retained.py"
~~~

The four original labels are fixed. For an incremental import, pass the original JSON files to `results.py --add` with their adjacent same-stem logs. Existing captures cannot be replaced. The `--complete` option requires both layouts at both lengths. Use the separate `study.py check` command for a fresh build.

## Native checks and Windows coverage

The [guard](guards.cpp) checks 18 row counts from 4 to 1,027 across six patterns including maximum and minimum activation bytes, signed scale extremes, finite half values, subnormals, signed zero and intentionally inconsistent activation sums. Each input is tested at the left and right edges of allocations with inaccessible guard pages. Weights, activation and row descriptor are read-only. Each calling convention passed all four MXCSR rounding modes and 259,728 outputs against the original and current GGML dots. An AVX2 test translation declined without linking the wide kernel. The [original log](guard.log) also records disabled modes, rejected malformed switch values and detection of a deliberate XMM6 clobber in the ABI adapter.

The Win64 bridge uses the real Windows prologue and epilogue assembled for Linux with PE-specific directives removed. Zig 0.15.2 also compiled the generated source into a Windows x86-64 COFF object. The [object metadata](coff.json) records its hash, sections, public symbol and the bytes of the two unwind sections. The [reader](coff.py) checks the 168-byte stack frame and saves of XMM6–15. The object itself is not distributed. These tests do not exercise a native Windows process, loader or exception unwinder.

## Repeat on Linux

Use an x86-64 Linux host with AVX-512 VNNI, CPUs 0, 2 and 4 available, GNU C++ 14.2.0, GNU binutils, OpenSSL development headers and the [desktop build tools](../../../../DESKTOP.md#linux-x86-64). The [build receipt](build.json) identifies the original shared static archives and generated source digests. The build requires the [pinned inputs](pins.json), including the assembly macros, the Win64 bridge and two [shared profiler files](../../q40-split/README.md). Export the matching release in a new directory. A rebuild can have different binary hashes. Install the same Granite model or place its pinned GGUF under `models`.

~~~bash
set -euo pipefail
d=results/desktop/granite-routing/retained
base=25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178
work=$(mktemp -d)
src="$work/source"
mkdir -p "$src/$d"
git archive "$base" scripts src/desktop tests results/desktop/q40-split/{profile.cpp,experiment.py} \
    | tar -x -C "$src"
cp -r "$d/." "$src/$d/"
cd "$src"
bash scripts/build_desktop.sh
python3 scripts/fetch_desktop.py granite-moe
python3 -BS "$d/study.py" build
python3 -BS "$d/study.py" guard
for layout in mapped repack
do
    for spec in smoke main
    do
        label=retained54-$layout
        opts=(--steps 16 --pairs 12)
        if [[ "$spec" == smoke ]]
        then
            label=retained54-smoke-$layout
            opts=(--steps 4 --pairs 2)
        fi
        taskset -c 0,2,4 python3 -BuS "$d/study.py" run --weights "$layout" \
            "${opts[@]}" --out "$work/$label.json"
        python3 -BS "$d/study.py" check "$work/$label.json" --reference "$d/raw/$label.json"
    done
done
~~~

For the optional COFF check, install the Zig Python package in a separate virtual environment or use your own Zig installation. Continue in the exported source directory. Compare the metadata to the original only when using the same compiler and options.

~~~bash
python3 -m venv "$work/zig"
"$work/zig/bin/python" -m pip install ziglang==0.15.2
"$work/zig/bin/python" -Bm ziglang cc -target x86_64-windows-msvc \
    -c build/retained54/fixed.S -o build/retained54/fixed.obj
python3 -BS "$d/coff.py" build/retained54/fixed.obj > "$work/coff.json"
cmp "$d/coff.json" "$work/coff.json"
~~~

On the original checkout, `results.py --complete --coff FILE` also checks a locally assembled object against the archive and reads all four independent controls.
