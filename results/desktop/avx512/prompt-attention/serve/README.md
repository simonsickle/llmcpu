# Uncached prompt attention on Qwen3 0.6B

[Results](summary.md) · [Capture hashes](captures.json) · [Native build](../build.json) · [Earlier server check](../../../kv-wide/server/README.md)

Two resident Linux servers map the same Qwen3 0.6B Q8_0 GGUF. A uses ordinary attention. B requests the two AVX-512 matrix products with `LLMCPU_FA512=1`. Both use three workers pinned to CPUs 0, 2 and 4, one 8,192-token slot, an 8,192-token batch, 256-token microbatches and FP16 keys and values. There is no GPU offload, speculative decoding or prefix reuse.

The controller builds three prompts from the [fictional directory](../../../document-alignment/staff.csv). The 512- and 4,096-ID variants start with different branch tokens. The 2,048-ID prompt uses the exact token array from the earlier server check. Each request must process every input token and report zero cached IDs. Every reply must finish at the four-token limit without truncation.

## Check before timing

The score check compares the complete SHA-256 digest of each pre-sampling FP32 vocabulary row, all streamed token IDs and the decoded text. Each arm produces 12 rows of 151,936 values. Four rows and winning IDs must also match the archived 2,048-ID run for the same dispatch setting. The optional AVX2 control disables VNNI and AVX-512 for both arms.

The first selected attention product must leave its trace during prefill of the first prompt on B. Only the automatic check and timing may emit the marker. The trace identifies first use in a process. Further operations can share the same implementation without emitting another marker. The controller checks the bundled launcher's command and environment, server counters, CPU masks, score positions, answer lengths and exit status.

Timing requires the original automatic score JSON and repeats the same prompts with full-vocabulary hashing off. Each prompt length has one warm-up request per server followed by six pairs, with A running first in rounds 1, 4 and 6. Servers run one request at a time. The other process can use at most one CPU accounting tick during a measured request. All answers must match the score check. The primary measurement is server prompt time. Wall time to first token and full response time include HTTP streaming. They exclude startup and tokenization.

## Verify offline

Run from the repository root with Python 3.11 or newer. These commands use no weights. Add `--complete --require avx2` to the collector to require all three captures.

~~~sh
set -eu
d=results/desktop/avx512/prompt-attention/serve
python3 -BS "$d/../verify.py"
python3 -BS "$d/test_prefill.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat the requests

Use the exact [native source](../after.sha256) and a server built from that source. Set `repo` to the source export containing `build/linux/bin/llama-server` and `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf`. Use an idle Linux machine with the CPU IDs listed above. The capture driver accepts a fresh executable digest. The archive collector requires the exact [published executable](../build.json).

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/serve
out=$(mktemp -d)
sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
args=(--repo "$repo" --server-sha "$sha" --pins "$d/after.sha256")
python3 -BS "$d/test_prefill.py" --source "$repo" -v
capture() {
    local kind=$1 name=$2
    shift 2
    taskset -c 0,2,4 python3 -BuS "$d/prefill.py" "$kind" "${args[@]}" "$@" \
        --out "$out/$name.json" >"$out/$name.log" 2>&1
    python3 -BS "$d/prefill.py" audit "${args[@]}" "$@" --out "$out/$name.json" | cmp - "$out/$name.log"
}
capture check fa97-mapped-check
capture check fa97-mapped-avx2-check --avx2
capture time fa97-mapped-time --proof "$out/fa97-mapped-check.json"
~~~

For a new archive, copy only the four Python files and this README into an empty serve directory next to the pinned native record. Run `collect.py --initialize --add FILE.json` on the first automatic check with its adjacent console log. Append later records with `--add`. Use `--compare DIR` to verify byte equality with the original JSON and logs. Existing captures cannot be replaced.
