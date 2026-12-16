# Forecasting the first strings and longer runs in a JSON array

Both builds of the [native fixture](trace.cpp) passed the same checks, including **120 combinations of forecast position, requested width and mode**. One build used optimization and the other used address and undefined behavior sanitizers. The fixture uses a one-byte tokenizer and explicit committed token IDs. Testing real Qwen output and measuring latency require a model run.

## Two independent proposals

The [earlier list experiment](../../grammar-qwen.md) used up to 15 source proposals per batch. This [candidate](schema_forecast.hpp) changes how the CPU plans guesses for `--draft schema` with full vocabulary scoring on Qwen3 0.6B or Qwen2.5 1.5B. The target sampler still decides which tokens to accept.

* `LLMCPU_SCHEMA_SEED=1` lets the planner try a single early guess after the model opens the first quoted value of an indented array. It uses the observed indentation and at most 15 tokens from the first three values. The input must be a single column with at least four entries. The first three must be distinct, printable ASCII strings that need no escaping. The planner checks the output prefix and the tokenizer round trip.
* `LLMCPU_SCHEMA_WIDE=1` with `--draft-tokens 63` lets an aligned forecast propose up to 31 tokens, then up to 63 after 16 further committed positions. A disagreement returns the source planner to its shorter budget. It can recover from a matching suffix.

[The transcript](result.log) covers flag combinations, clipping, conflicting literal predictions, request reset, a tokenizer mismatch, exact tails and rollback to an earlier committed prefix. The [records](native.json.gz) include both logs, the original file contents and build receipts. The [verifier](verify.py) regenerates the [candidate patch](candidate.patch.gz), applies it and the [Git patch](release.patch.gz) independently, and compares the [four changed files](after.sha256) to the [server build record](../../avx512/prompt-attention/variants/schema108.json).

## Verify and replay

From the repository root use Python 3.11 or later and GNU patch. Add `--history` to check the input files against [the exact source revision](https://github.com/simonsickle/llmcpu/commit/546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113) if its SHA-256 Git history is available. The [recorder](record.py) uses files on the original Linux machine.

~~~bash
set -euo pipefail
d=results/desktop/grammar-qwen/forecast
python3 -BS "$d/verify.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

To rebuild the fixture on Linux, use g++ with C++17 and sanitizer support and run the following in the same shell. The [runner](trace.sh) compiles both versions and compares the transcripts. Rebuilt binaries can have different hashes.

~~~bash
work=$(mktemp -d)
python3 -BS "$d/verify.py" --unpack "$work/src"
bash "$d/trace.sh" "$work/src" "$work/test"
python3 -BS "$d/verify.py" --fresh "$work/test"
~~~

To recreate the desktop candidate, set `s` to a separate clean source export of the linked revision. The [builder](patch.py) expects the original files and an unused output path.

~~~bash
work=$(mktemp -d)
python3 -BS "$d/patch.py" "$s" "$work/proposal.patch"
gzip -dc "$d/candidate.patch.gz" | cmp - "$work/proposal.patch"
patch -d "$s" -p1 -F0 --forward --batch -s <"$work/proposal.patch"
(cd "$s" && sha256sum -c "$OLDPWD/$d/after.sha256")
~~~
