# Paired Qwen3 attention on one to four CPU workers

[Verified requests](summary.md) · [Capture hashes](captures.json) · [Native build](build.json) · [Worker-by-worker graph checks](../workers/README.md) · [Original server protocol](../server/README.md)

The experiment asks whether the paired AVX-512 attention kernel can help a person streaming a long answer at different CPU worker counts. The [staged patch](release.patch.gz) changes only the allowed thread counts in the native selector and expands its native partial-result test. The same kernel, attention math, mask rules and opt-in switch apply. This experiment does not determine the default CPU policy.

## What runs

A and B use separate resident copies of the same Linux b13171 server on an AMD EPYC 9V74 VM, with one model slot apiece. Only one receives a request at a time. Both use Qwen3 0.6B Q8_0, FP16 key and value storage, a 4,096-token context, 256-token microbatches, no GPU layers and greedy sampling. A leaves the optional switch unset. B sets `LLMCPU_KV512=1`. The commands keep old grouping off, require strict affinity and disable polling. Both arms in one comparison use the same weight layout. Each timing needs the exact corresponding score proof, including the CPU IDs and server digest.

| Workers | Linux CPU IDs | Hex mask |
| ---: | --- | --- |
| 1 | 0 | 0x1 |
| 2 | 0, 2 | 0x5 |
| 3 | 0, 2, 4 | 0x15 |
| 4 | 0, 2, 3, 4 | 0x1d |

The VM has four CPUs of quota. Worker placement can change the ordering of partial sums, so [the direct comparisons](../workers/compare/README.md) check common token histories separately. The historical three-worker path remains eligible. The [generator](prepare.py) derives each worker's controller from the exact earlier `serve.py`, `protocol.py` and `test_serve.py`.

The [native fixture](candidate.patch.gz) exercises 12 cases for each of one to five workers. These include masked interior spans, a fully masked final partition, a missing mask, a score cap and a cache over 4,096 positions. It checks partial maxima, sums, each value element and surrounding guards before reduction. With the switch set, 50 of 180 chunks must use the wide path. All 180 must stay on the fallback in five other runs covering an unset switch, AVX2 restrictions, 256-bit VNNI, a zero switch and a nonnumeric switch.

The [HTTP protocol](../server/README.md) checks the first paired marker for a 2,034-token prompt exactly when the 2,049th key becomes visible. The 2,033-token prompt never crosses that boundary. A timing run preloads each length and then processes a single prompt token per request. The first generated token comes from that prompt operation. The main clock spans the next 15 one-token operations. Ratios above one favor the candidate. The eight pairs start in order A B B A B A A B.

Each score check verifies token IDs, text, prompt counts, cache credits and SHA-256 of all 151,936 FP32 scores at each output position. The 16-token output budget ignores EOS. These samples establish consistency on two repeated long histories and their controls. They do not assess answer quality or establish a GPU comparison.

## Verify without a model

From a checkout containing these files, use Python 3.11 or newer. The history check reconstructs both the original edit and the staged Git tree in memory.

~~~bash
d=results/desktop/kv-wide/spread
(cd "$d" && sha256sum -c SHA256SUMS)
python3 -BS "$d/archive.py" --history .
python3 -BS "$d/test_archive.py"
~~~

The checker recreates the four controllers in temporary directories, verifies the source and build receipts, checks the raw JSON and console bytes including all proof digests, and recomputes both tables. The native and independent score checks are recorded at capture time. Verifying floating-point arrays again requires a live replay.

Use `--require` followed by capture labels to require specific rows. An example is `--require 2-mapped-check 2-mapped-time`. The optional `--complete` check requires all three new worker counts to have mapped score and timing records, plus an AVX2 score control at two or four workers. `--add` imports named JSON files from the original executable with matching console logs. The checker refuses to replace existing measurements.

## Fresh Linux replay

Use the [desktop build prerequisites](../../../../DESKTOP.md), an AVX-512 VNNI Linux host with the CPU IDs above and a complete local history. These commands export the measured source, apply the exact staged diff and reconstitute the worker-specific drivers. The new directory contains the downloaded source and model. Use a separate directory for each repeat.

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/spread"
base=3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474
repo=$(mktemp -d)
git archive "$base" src scripts tests results/desktop/document-alignment/staff.csv | tar -x -C "$repo"
drivers="$repo/drivers"
python3 -BS "$d/archive.py" --history . --drivers "$drivers" --patch "$repo/apply.patch"
cd "$repo"
git apply apply.patch
git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git .deps/llama.cpp
test "$(git -C .deps/llama.cpp rev-parse HEAD)" = 88405c1afe4557e6e90e078650d94d61a3a568aa
cmake -S src/desktop -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux --target llama-server check-kquants --parallel 3
LLMCPU_KV512=1 build/linux/bin/check-kquants
LLMCPU_KV512=1 LLMCPU_AVX512=0 LLMCPU_VNNI=0 build/linux/bin/check-kquants
for n in 1 2 3 4; do python3 -BS "$drivers/$n/test_serve.py"; done
python3 scripts/fetch_desktop.py qwen3-0.6b
binary="$repo/build/linux/bin/llama-server"
sha=$(sha256sum "$binary" | cut -d' ' -f1)
out="$repo/replays"
mkdir "$out"
python3 -BS "$d/archive.py" --source "$repo" --commands > "$repo/replay.sh"
source "$repo/replay.sh"
python3 -BS "$d/archive.py" --compare "$out"
~~~

The generated commands repeat the archived configurations. The fresh check accepts a new executable digest, revalidates the matching score proof for each timed record, then checks the original token histories and all score digests. Timing values can vary.
