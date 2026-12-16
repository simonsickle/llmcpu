# Three CPU workers issuing GPT-OSS read requests

The serial and cooperative readers covered the same **46,476 page windows** in a [native fixture](trace.cpp). Each selected 22,126 ranges for simulated read advice. Both the optimized and sanitizer builds passed. The fixture uses real route counts and simulated memory. Model answers, storage traffic and latency require a separate server comparison.

## What changes

[STBLarge §4.2](https://github.com/joyzhang14-14/STBLarge/blob/7fc28365981307c0c9ae716ea33bf13e3e97b058/docs/STBLarge-technical-report.pdf) discusses prioritizing requested expert weights. In this Linux experiment, the [existing reader](../../read-ahead.md#reading-gpt-oss-without-a-pack) still chooses ranges from the actual gate, up and down projections. With `LLMCPU_RAW_TEAM=1`, three existing CPU workers can share the page checks and read requests. The [earlier experiment](../down/README.md) delayed down-projection requests on a single worker.

Worker zero prepares a [queue](raw_team.hpp) of at most 288 windows of up to 2 MiB each. Each worker checks one window and then claims additional work from a common counter. Two barriers make the queue visible and ensure every worker has finished before the scratch area is reused. The operating system can process the requests in a different order. The matrix work and the model's expert choices stay unchanged.

The experimental path requires GPT-OSS 20B MXFP4, Linux with 4 KiB pages, three workers, two to 64 input positions and at least 16 selected experts. Use `LLMCPU_RAW_DEMAND=1` with `--weights stream-gguf` and leave next-layer predictions off. Single-token operations keep the serial path.

## Test coverage

The [route history](../../mxfp4-tickets/routes/database.json) contains 1,560 layer selections. The first 23 cover multiple tokens. The last prompt layer and all 64 decode steps across 24 layers have singleton selections. Each eligible layer has 12 cases across the two gate/up orders, two starting offsets within a page and three simulated residency states. The test compares addresses, lengths and payload bytes with the serial visitor in all 276 cases. It also checks disabled controls, malformed inputs, failed advice, nested dispatch and reuse of the queue storage.

The [GCC 14.2 transcript](result.log) covers one build. The [original records](native.json.gz) include both builds, compiler and input hashes, route counts, full console output and the five starting files for this change. The [verifier](verify.py) independently recalculates the window and advice totals and checks that the [generated patch](candidate.patch.gz) and [staged patch](release.patch.gz) produce the same [six files](after.sha256). The [recorder](record.py) uses paths on the original test machine.

## Verify offline

From the checkout root with Python 3.11 or later, run the following. Add `--history` to check the five original files and the absence of the new header at [the source revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113) in a repository containing its SHA-256 Git history.

~~~bash
set -euo pipefail
d=results/desktop/read-ahead/team
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Rebuild the fixture on Linux

Use a C++17 compiler, the b13171 headers in `.deps/llama.cpp` and an executable scratch directory. The [runner](trace.sh) uses POSIX threads and synthetic page states. The second build enables address and undefined behavior sanitizers.

~~~bash
set -euo pipefail
d=results/desktop/read-ahead/team
work=$(mktemp -d)
python3 -BS "$d/verify.py" --unpack "$work/src"
bash "$d/trace.sh" "$work/src" "$work/native"
bash "$d/trace.sh" "$work/src" "$work/checked" --sanitize
python3 -BS "$d/verify.py" --fresh "$work/native" "$work/checked"
~~~

To reconstruct all desktop sources, start with a clean export of the same revision, set `s` to the export's absolute path and run the [patch builder](patch.py).

~~~bash
set -euo pipefail
d=results/desktop/read-ahead/team
work=$(mktemp -d)
python3 -BS "$d/patch.py" "$s" "$work/candidate.patch"
gzip -dc "$d/candidate.patch.gz" | cmp - "$work/candidate.patch"
patch -d "$s" -p1 -F0 --batch --forward -s <"$work/candidate.patch"
(cd "$s" && sha256sum -c "$OLDPWD/$d/after.sha256")
~~~
