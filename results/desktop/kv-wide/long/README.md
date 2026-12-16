# Paired AVX-512 attention through 8,192 positions

[Native manifest](build.json) · [Archived logs and source inputs](native.json.gz) · [Three-file patch](release.patch.gz) · [Integrated baseline](../hint/integrated/README.md)

In a fresh process, set `LLMCPU_KV512=1` and `LLMCPU_KV512_LONG=1` to enable the extended range. The separate `LLMCPU_KV512_PREFETCH=1` switch still requires 2,048-byte position strides for both keys and values. The original short selector stays in place. The extension requires 4,097 to 8,192 padded columns, one to four workers and FP16 positive zero at mask positions 2,048 and 4,096. Padding alone cannot qualify a request. A hole at either boundary declines even if later keys are visible.

The Linux native tests compare every worker’s complete FP32 partial buffer with the b13171 reference before reduction, including untouched guards. The 18 long cases cover workers one through five, a fully visible 8,192-row mask, padded tails, masks with gaps, absent masks, capped scores, independent K and V strides and out-of-range lengths.

| Build | Paired chunks selected | Long chunks selected | Isolated processes | Additional chunks checked |
| --- | ---: | ---: | ---: | ---: |
| Normal | 50 / 180 | 100 / 270 | 20 | 1,650 |
| AVX2 only | 0 / 180 | 0 / 270 | 20 | 1,650 |

The [link driver](link.py) checked the dependency graph and replayed the original link. The control matched the original server byte for byte. The candidate replaced only the three tested GGML libraries. The [integrated CLI matcher](../hint/integrated/cli.py) describes the original control build. Server runs under `serve/` have separate checksums.

## Verify without a model

Run in this directory with Python 3.11 or newer and GNU patch. The checker replays the authored and staged patches against the original files, checks the source inventory, reconstructs the dispatch markers and validates the recorded control and candidate links.

~~~bash
sha256sum -c SHA256SUMS
python3 -BS archive.py
~~~

For a fresh source export, start at the repository root with a complete SHA-256 history and the [desktop build prerequisites](../../../../DESKTOP.md).

~~~bash
set -euo pipefail
d="$PWD/results/desktop/kv-wide/long"
work=$(mktemp -d)
bash "$d/../hint/integrated/rebuild.sh" "$work/base"
s="$work/base/src"
gzip -dc "$d/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
python3 -BS "$d/archive.py" --source "$s"
for mode in wide restricted; do
    flag=OFF
    if [[ "$mode" == restricted ]]; then flag=ON; fi
    b="$work/$mode"
    cmake -S "$s/src/desktop" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA="$PWD/.deps/llama.cpp" -DLLMCPU_TEST_AVX2_ONLY="$flag"
    cmake --build "$b" --target check-kquants --parallel 1
    env -i PATH="$PATH" LLMCPU_STOCK=0 LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1 \
        LLMCPU_KV512_LONG=1 "$b/bin/check-kquants"
    bash "$d/guard.sh" "$s" "$b" "$work/$mode-guard" "$mode"
done
~~~

For a fresh link comparison, independently run the integrated rebuild script with `"$work/original" --build` and then `python3 -BS "$d/link.py" "$work/original/src/build/linux" "$work/wide" "$work/link"`. Binary hashes can vary with the compiler and build paths.
