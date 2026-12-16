# Qwen3 0.6B with two implementations of paired attention

[Checked captures](summary.md) · [Server binaries and object hashes](../build.json) · [Original long-context study](../../../kv-wide/long/serve/README.md)

Both servers run on **Linux**. One uses GCC functions. The other calls the [verified Windows x64 instructions](../README.md) with the Microsoft calling convention. This measures numerical agreement. Windows loading, MSVC compilation and native Windows performance remain untested.

Each executable handles five requests per arm using mapped Q8_0 weights, FP16 keys and values, three workers and an 8,192-token context. Both arms use paired attention and prefetch through 4,096 keys. Only the extended arm keeps pairing past that boundary. The prompts have 4,095, 4,097 and 7,169 tokens, including warm repeats of the latter two lengths.

Each request returns 17 greedy tokens. [The verifier](../linked.py) compares every token, response text, cache count, CPU mask, launch setting and process exit status against the [original Linux capture](../../../kv-wide/long/serve/raw/long91-3-mapped-check.json.gz). It also checks all 85 full-vocabulary FP32 digests per arm, covering 12,914,560 values. The archived clocks are diagnostic data.

## Verify offline

From the repository root, use Python 3.11 or newer and GNU patch. This requires no model or executable. The collector checks the native build receipt, audits each decompressed report and compares the reconstructed console output with its original log byte for byte.

~~~bash
d=results/desktop/avx512/windows-paired/serve
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

Use `--complete` to require both hosts. Use `--compare DIR` to compare the archived JSON and logs with their original uncompressed files.

## Repeat on Linux

Complete the [native reproduction](../README.md#reproduce-on-linux) through the four server links. Keep `s` and `work` from that shell. Put the pinned model at `models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf` in the repository root. Run on an AVX-512 VNNI system with CPUs 0, 2 and 4 available.

~~~bash
set -euo pipefail
p="$PWD/results/desktop/avx512/windows-paired"
out=$(mktemp -d)
for host in external normal; do
    repo="$out/$host"
    mkdir -p "$repo/build"
    cp -a "$s"/{src,scripts,tests,examples,README.md,DESKTOP.md,llmcpu.ps1,Makefile} "$repo/"
    ln -s "$PWD/models" "$repo/models"
    ln -s "$PWD/results" "$repo/results"
    ln -s "$work/servers/$host" "$repo/build/linux"
    sha=$(sha256sum "$repo/build/linux/bin/llama-server" | cut -d' ' -f1)
    f="$out/windows94-$host-check"
    python3 -BS "$p/check.py" --source "$repo"
    python3 -BS "$p/linked.py" test --source "$repo"
    taskset -c 0,2,4 python3 -BuS "$p/linked.py" check --repo "$repo" \
        --server-sha "$sha" --out "$f.json" >"$f.log" 2>&1
    python3 -BuS "$p/linked.py" audit --server-sha "$sha" --out "$f.json" | cmp - "$f.log"
done
~~~

Fresh builds can have different hashes and timestamps. The replay command uses each local binary's digest. Collection accepts only the executables identified in the original build record.

## Archive original runs

Start with `collect.py` and this README in an empty `serve` directory. Each JSON must have its matching log beside it. Either host can be added first. Repeating an identical addition leaves the files unchanged. A different capture under the same name is rejected.

~~~bash
d=results/desktop/avx512/windows-paired/serve
python3 -BS "$d/collect.py" --add "$out/windows94-external-check.json"
python3 -BS "$d/collect.py" --add "$out/windows94-normal-check.json" --compare "$out" --complete
~~~
