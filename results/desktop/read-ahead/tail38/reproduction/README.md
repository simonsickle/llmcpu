# Replaying the second page check

The [experiment](../README.md) ran on a development build. The trigger gave no reliable completion gain. The [patch](tail.patch) is archived for independent replication only. Normal llmcpu builds do not implement this experimental switch.

## Build identity

Start with a private copy of the original metadata-priority reader from revision `2172377`. Check the [baseline fingerprints](look37.sha256) before applying the patch. The [patched fingerprints](tail38.sha256) cover the two changed runtime files, the C++ fixture and the same four benchmark and launcher modules. Both timing arms used **one** patched executable. The harness imported the frozen baseline Python modules. The archived [runner](run.py) uses the current working directory for that import. Its [trace checker](tail_trace.py) attributes additional probes, scores and predictions within the existing graph budget.

| Artifact | SHA-256 from the experiment |
|---|---|
| Pinned GPT-OSS 20B GGUF | `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901` |
| `build/tail38/llama-server` | `6bf35fdaa890e7cfe7ed8d81296ffbb6491be9d9f95a1e7d4a9160bf0e109f82` |
| `build/tail38/check-desktop-logits` | `6dfc6f614d7c78069dbbf5dc7905e91e7411dacfd1b6b45ec6b0220b2bacac99` |
| `build/tail38/check-kquants` | `cd8fd691c9ff5fe9e9e31ff6cdb2ef97bc014cf8b449bc83cabea58b06930cc7` |

The separate earlier four-way study used the `look37` server `41b37ba1bd4f6f588cfc2e7fc94d4c7d65c16046a70d0ddc3d82711d48f644e5` and checker `be307e6fab96875b1c35ff84e1661986ff252e2c36675dbb42610e6c4fb714a7`. The timing label `issue` in this archive selects the same original trigger using the **tail38** server. In `issue-tail` the runner also sets `LLMCPU_RAW_TAIL=1`. Each arm uses `LLMCPU_RAW_DEMAND=1`, `LLMCPU_RAW_META=1`, `LLMCPU_RAW_NEXT=issue` and `--weights stream-gguf`. Observation substitutes `observe` for `issue`. The mapping and plain layer score controls run without metadata priority or prediction.

## Recompute the archived pairs

From the archived `tail38` report directory, the [pair calculator](pairs.py) reads only JSON files. It prints a CSV to standard output and medians with wins to standard error. `IT` means the original trigger launched first. The `_ratio` columns divide I by T. The `_delta` columns subtract I from T. A negative process-read delta means fewer bytes were charged to T.

~~~sh
sha256sum -c SHA256SUMS
python3 -BS reproduction/pairs.py | cmp - pairs.csv
~~~

## Rebuild in isolation

Use Linux on x86-64 with 4 KiB pages and AVX-512 VNNI, Python 3.11 or later, CMake, Ninja, and llama.cpp b13171 at `88405c1afe4557e6e90e078650d94d61a3a568aa` under `.deps/llama.cpp`. Start in the archived report directory. Set `SRC` to a separate, clean copy of the baseline containing the pinned local GGUF, the archived `oss-full.json` and `oss-active.json` references, and the upstream source checkout. The build uses a new directory. Toolchains and absolute build paths can change executable digests.

~~~bash
set -eu
R=$PWD/reproduction
cd "$SRC"
sha256sum -c "$R/look37.sha256"
patch --batch --forward --fuzz=0 -p1 < "$R/tail.patch"
sha256sum -c "$R/tail38.sha256"
B=build/tail-experiment
test ! -e "$B"
cmake -S src/desktop -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$B" --parallel 3 --target check-kquants check-desktop-logits llama-server
for mode in observe issue; do
    LLMCPU_STOCK=0 LLMCPU_TRACE=1 LLMCPU_RAW_META=1 LLMCPU_RAW_DEMAND=1 \
        LLMCPU_RAW_NEXT="$mode" LLMCPU_RAW_TAIL=1 "$B/bin/check-kquants"
done
~~~

## Run the six jobs

Keep `R`, `B` and the working directory from the preceding commands. Close all other readers of the pinned GGUF before the cold trials. The Linux drop request targets only that owned, single-link file after checks of identity, size and SHA-256. The lock is advisory. The runner requires zero resident GGUF pages immediately before each cold launch. Host and device caches can remain warm.

The original job queue interleaved unrelated experiments **between** these six jobs. There was no drop before the last short-question job. Running the jobs consecutively can give different initial residency. Check `prelaunch_resident_pages` for every arm.

~~~bash
export OPENBLAS_NUM_THREADS=1 TMPDIR=/dev/shm
out=local-runs/tail-replication
mkdir -p "$out"
run=(taskset -c 0,2,4 python3 -Bu "$R/run.py" --binary "$B/bin/llama-server")
for check in decode full; do
    "${run[@]}" --stage both --scores "$check" --drop-gguf --out "$out/$check.json"
done
for prompt in tiny short code; do
    "${run[@]}" --stage issue --prompt "$prompt" --rounds 6 --drop-gguf --out "$out/$prompt.json"
done
"${run[@]}" --stage issue --prompt short --rounds 6 --out "$out/warm.json"
python3 -BS "$R/pairs.py" "$out" > "$out/pairs.csv"
~~~

The original mask was `0x15`. Adjust the three CPUs for another machine. Each report needs a fresh path. The score runner checks the mapped reference, complete FP32 score hashes and graph coverage. The timing runner requires the same input, generated-ID digest and logical selected volume within each prompt. Compare the resulting digests with the archive as well as the latency distributions. Different launch conditions can affect even the sign of a small timing difference.
