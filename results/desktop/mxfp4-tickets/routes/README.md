# GPT-OSS 20B expert membership across consecutive inputs

**Use ordered verification when replaying the singleton decisions in pairs.** The [singleton replay](database.json) records 64 real decode inputs in order after a 32-token prefix. The [ordinary width-two replay](paired-v2.json) groups those same inputs as (0, 1), (2, 3), through (62, 63). Changing the width changed 62 score rows, two top IDs and 53 of 768 layer pairs' expert counts. Both llmcpu and the independent llama.cpp b13171 checker showed exactly the same score differences.

With the existing `LLMCPU_STABLE=15` mode, the [ordered width-two replay](paired-stable.json) reproduced **all 64 singleton score rows and all 768 aligned layer pairs' expert counts**. Both grouped runs used the same executable. The observer writes data during inference, so these checks cannot establish latency.

| Check | Score rows changed | Top IDs changed | Layer pairs with changed counts |
| --- | ---: | ---: | ---: |
| llmcpu vs b13171, one input | 0 | 0 | Upstream has no observer |
| llmcpu vs b13171, two inputs | 0 | 0 | Upstream has no observer |
| Ordinary pairs vs singletons | 62 | 2 | 53 |
| Ordered pairs vs singletons | 0 | 0 | 0 |

The first two rows matched even with ordinary pairing. Every subsequent score hash differed from its singleton counterpart. The next-token winner changed from 1,131 to 69,974 after input 25 and from 279 to 793 after input 27, counting inputs from zero. Each run consumed the original delivered IDs even after the first difference. This keeps the histories aligned. The counts do not describe how independently generated completions would diverge.

The original [strict comparison](paired.py) rejected the ordinary width-two run. Its [diagnostic](rejected.txt) records the first changed row at input 2 and the first changed route at inputs 8–9, layer 17. The revised diagnostic records differences in full and adds an independent width-two upstream run. Of the 53 changed layer pairs, 48 changed which experts were active and 37 changed which experts were shared. These groups overlap.

## How much do consecutive inputs share?

A pair of four-expert selections can share zero to four experts. Each histogram counts a layer once, even though three projections use its selection.

| Pair selection | 0 | 1 | 2 | 3 | 4 | Layer pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary width two | 124 | 183 | 228 | 188 | 45 | 768 |
| Ordered width two and aligned singleton masks | 126 | 188 | 229 | 180 | 45 | 768 |
| All adjacent singleton pairs | 224 | 373 | 493 | 349 | 73 | 1512 |

The ordered run visited **4,778 distinct expert indices across layer pairs** out of 6,144 input-to-expert assignments. Summing the intersection sizes gives **1,366** shared selections. Ordinary width two had 1,383 shared selections. An index reused at a different layer or in a different pair counts again. A histogram describes this one history. It cannot predict memory traffic, typical overlap across prompts or a speedup. The all-neighbor row overlaps in time and shares observations with the aligned row.

## What the checks cover

* The public [database control](../../oss-assistant/raw/control.json) contains exactly 32 prompt IDs and 64 delivered greedy IDs. The first delivered token came from prompt processing. Each replay feeds all 64 delivered IDs back to the model, then scores the next token at every step. The first 63 singleton and ordered next-token IDs and full score hashes agree with the direct run in the [earlier proof](../../oss-assistant/raw/proof.json). The 64th prediction lies beyond that response.
* Each checker compares full 201,088-element FP32 rows and top IDs, covering **12,869,632 FP32 values per run**. It rejects nonfinite scores. The reports retain SHA-256 of the raw little-endian score bytes per position and over the entire continuation. They contain no activation values or model weights.
* The checker processes positions 0–31 as one prefix and 32–95 as continuation. The first 23 layers route all 32 prompt rows, then the final layer routes only the last prefix row because only its logits are requested. The next 64 positions request all logits. The grouped loader reported a 128-token sliding window, longer than the 96-position history. Ordered verification applies to the contiguous, causal, all-output continuation. The study does not isolate a particular attention operation as the cause of the ordinary width effect. It does not exercise window eviction, long-context decoding, position shifts or rollback.
* The [observer](routes.cpp) interposes on `llmcpu_hint` with the GNU linker's `--wrap`. Worker zero calls the hook after completing the counts for one projection. The wrapper forwards the original call unchanged, checks for mapped 2,880 × 2,880 × 32 MXFP4 weights and records the tensor name, slot count, token count and all 32 expert multiplicities. Gate and up each see one activation slot, down sees four. The grouped builder changes only the accepted token width to include two.
* The singleton run recorded **4,680 callbacks** and each grouped run **2,376 callbacks**, including 72 prompt callbacks each. Every graph visits layers 0–23 once, with all three projections agreeing. A grouped count of two means the expert was selected in both inputs. Counts alone cannot say which member of the pair used an unshared expert. Singleton masks retain the per-input membership. Neither representation contains rankings within the top four.

## Reading the files

`database.json` stores `masks[decode_input][layer]` as eight lowercase hex digits. Bit zero represents expert zero and bit 31 represents expert 31. Each entry has exactly four bits set. `prefill[layer][expert]` stores prompt counts separately. `order[graph][layer]` is `g` when gate precedes up and `u` for the reverse order. Down always comes last. Graph zero is the prefix. `overlap.aligned` counts disjoint pairs and `overlap.neighbors` includes every adjacent pair. Both contain per-layer histograms.

Both grouped files pin the complete singleton report. They store projection order, dispatch markers and score evidence with the digest of the full observed event stream. For each `[pair][layer]`, `occupied` is the union of the two expert selections and `shared` is the intersection. Adding the two bits for expert e gives its exact multiplicity. Reconstructing every recorded event uses only these two masks, projection order and the shared prefix counts.

In `paired-v2.json`, each entry in `comparison.route_changes` lists the first input index, layer index, expected union, expected intersection, observed union and observed intersection. `changed_winners` lists the input index and both next-token IDs. The offline tests include same-size expert substitutions, swapped projections, missing groups, altered histories, invalid dispatch and deliberately swapped lanes to show the ambiguity of counts.

## Offline verification

Run in the current published repository with Python 3.11 or newer. The [link record](link.json) retains observer sources, executable, checker object and static archive hashes from both builds. The archived traceback shortens local paths to their file names. The record includes the original log digest. The offline audit recreates the original failure from the ordinary grouped masks and independently checks that the ordered masks pass the same assertion.

The ordinary width-two diagnostic used the first 2,906 bytes of `pair_diff.py`. The remaining functions were appended for offline checks before the ordered run. Both the original prefix and the complete file have pinned SHA-256 values. To recover the original helper in a separate directory, copy `audit.py`, `capture.py`, `verify.py` and `paired_v2.py` there, then run `head -c 2906 "$D/pair_diff.py" > pair_diff.py` from that directory with `D` set to the absolute archive path.

~~~bash
D=results/desktop/mxfp4-tickets/routes
(cd "$D" && sha256sum -c SHA256SUMS)
python3 -BS "$D/archive.py"
python3 -BS "$D/test_audit.py"
python3 -BS "$D/test_pairs.py"
python3 -BS "$D/test_reports.py"
python3 -BS "$D/test_diff.py"
~~~

## Replay on Linux

Follow the [source checkout and build instructions](../README.md#rebuild-on-linux) and keep the same shell variables. Start this block in the current published checkout. Set `MODEL` to the absolute local path of `gpt-oss-20b-MXFP4.gguf` from [ggml-org/gpt-oss-20b-GGUF](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/tree/41e8a94d15d62070b36cf4553a0250717ecf46b8). The launcher checks all 12,109,566,624 bytes against the model digest. Use a Linux x86-64 AVX-512 VNNI host with three available CPUs numbered below 64. Replace the recorded affinity below consistently if necessary. Fresh output paths are required.

~~~bash
set -eu
D="$P/routes"
CURRENT=$PWD
R="$WORK/routes"
mkdir "$R"
(
    cd "$SRC"
    cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_REFERENCE_ONLY=OFF -DLLMCPU_PROFILE=OFF -DLLMCPU_TEST_AVX2_ONLY=OFF
    cmake --build build/linux --parallel 3 --target check-desktop-logits
    cmake -S src/desktop -B build/upstream -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLMCPU_REFERENCE_ONLY=ON
    cmake --build build/upstream --parallel 3 --target check-desktop-logits
    bash "$D/build.sh" "$R/check-routes" > "$R/build.log"
    bash "$D/build-pairs.sh" "$R/check-pairs" > "$R/build-pairs.log"
    taskset -c 0,2,4 python3 -BS "$D/capture.py" --repo "$CURRENT" \
        --model "$MODEL" --checker "$R/check-routes" --steps 64 --out "$R/database.json"
    grouped=(--repo "$CURRENT" --model "$MODEL" --checker "$R/check-pairs" --single "$R/database.json")
    taskset -c 0,2,4 python3 -BS "$D/paired_v2.py" "${grouped[@]}" --out "$R/paired-v2.json"
    taskset -c 0,2,4 python3 -BS "$D/paired_stable.py" "${grouped[@]}" --out "$R/paired-stable.json"
)
python3 -BS "$D/pair_diff.py" --single "$R/database.json" \
    --paired "$R/paired-v2.json" --stable "$R/paired-stable.json"
~~~

These scripts use the same static checker object and library set for both wrapped executables. The independent checker uses a separate build tree without the llmcpu CPU hooks. Model processes run sequentially. Every launch disables repacking. Each observed launch requires the native AVX-512 VNNI row markers for MXFP4 and Q8_0. The proof files use the fixed public history only. A fresh build can change executable hashes.

To reproduce the initial rejection separately, run the original strict checker after the singleton capture. This block expects the specific failure observed here. The diagnostic check above is the appropriate way to measure any differences on another build.

~~~bash
(
    cd "$SRC"
    if taskset -c 0,2,4 python3 -BS "$D/paired.py" --repo "$CURRENT" \
        --model "$MODEL" --checker "$R/check-pairs" --single "$R/database.json" \
        --out "$R/strict.json" > "$R/strict.log" 2>&1
    then
        echo "The ordinary build reproduced all singleton decisions on this host."
    else
        grep -F 'width-two mismatch after input 2,' "$R/strict.log"
        grep -F 'ValueError: group 5, layer 17, g expected' "$R/strict.log"
    fi
)
~~~
