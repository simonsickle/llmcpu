# Windows-targeted prompt attention in a Linux Qwen3 server

[Results](summary.md) · [Capture hashes](captures.json) · [Server link record](link.json) · [Windows instructions](../README.md)

The [driver](abi.py) compares two Linux servers on the same mapped Qwen3 0.6B Q8_0 model. One server uses native GCC functions. The other calls the Windows-targeted instructions through the Microsoft x64 calling convention. Both request the same five AVX-512 operations in prompt attention. These are the two matrix products counted together, key transposition, uniform mask handling, maximum reduction and softmax.

Each server receives uncached prompts of 512, 2,048 and 4,096 tokens with three workers on Linux CPUs 0, 2 and 4. It generates four tokens per request. Each of the 12 decisions records a digest of the complete FP32 vocabulary vector, covering 1,823,232 values per server. The AVX2 control disables both AVX-512 and VNNI on the same two binaries. The score checks also compare tokenized inputs, cache use, generated IDs, text, stop conditions and prompt work with the corresponding [Linux reduction](../../../both/serve/summary.md) and [earlier Microsoft x64](../../../../windows/serve/summary.md) records. These are fixed-length checks. They do not assess answer quality or native Windows throughput.

## How the executables were built

The [linker](link.py) first reproduced the [Linux control binary](../../../../variants/control.json). The other two links used the respective CPU libraries from the [graph comparison](../build.json) with the rest of the link inputs fixed. The external build also requests a non-executable stack. Its CPU library contains six prompt functions and four decode functions compiled for Windows. The original host checked their instruction bytes and offsets in the linked server. Both model launches use the same source export, including the [maximum](../../max/README.md) and [softmax](../README.md) changes. The export covers 351 files.

All execution took place on Linux. Loading the binaries on Windows, MSVC caller behavior and performance on a Windows host remain untested.

## Verify offline

Use Python 3.11 or newer from the repository root. The [collector](collect.py) checks the recorded links and previous experiments, replays every archived score comparison, reconstructs each transcript and rebuilds the table and hashes in memory. Use `--complete` with the collector to require both automatic and AVX2 reports. No model, compiler or server is needed for this step.

~~~bash
set -euo pipefail
d=results/desktop/avx512/prompt-attention/reductions/windows/both/serve
python3 -BS "$d/link.py" "$d/link.json"
python3 -BS "$d/test_abi.py" -v
python3 -BS "$d/test_collect.py" -v
python3 -BS "$d/collect.py"
(cd "$d" && sha256sum -c SHA256SUMS)
~~~

## Repeat with the recorded Linux binaries

The live driver checks the exact source, server and GGUF hashes. The build paths in the link record are specific to the original Linux host. In the same shell, set `s` to the directory containing `normal/src` and `external/src`. Each export needs its own `build/linux/bin/llama-server` and access to the original model file. An independent build can have a different digest.

~~~bash
s=/dev/shm/abi119
out=$(mktemp -d)
python3 -BS "$d/abi.py" preflight --link "$d/link.json" --source "$s"
for mode in check avx2; do
    extra=()
    if [[ $mode == avx2 ]]; then extra+=(--avx2); fi
    path="$out/abi119-$mode"
    taskset -c 0,2,4 python3 -BuS "$d/abi.py" check --link "$d/link.json" \
        --source "$s" "${extra[@]}" --out "$path.json" >"$path.log" 2>&1
    python3 -BS "$d/abi.py" audit --link "$d/link.json" --out "$path.json" | cmp - "$path.log"
done
~~~

Each live capture has its own process details. The offline audit checks the new observations against the pinned server identities, expected dispatch and earlier vocabulary digests. The collector’s `--compare` option is for checking the original archived files byte for byte.
