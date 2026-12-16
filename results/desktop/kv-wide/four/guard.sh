#!/usr/bin/env bash
# From repository root after compiling the candidate. Arguments: source export, build, new work dir, wide|restricted.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
src=$1
build=$2
out=$3
case "$4" in
    wide) active=1 ;;
    restricted) active=0 ;;
    *) exit 2 ;;
esac
test ! -e "$out" && test ! -L "$out" || exit 2

mkdir -p "$out"
g=.deps/llama.cpp/ggml
lib="$build/llama/ggml/src"
archives=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
sha256sum "${archives[@]}" "$d/partial.cpp" "$d/guard.sh" "$src/tests/paired_attention.inc" \
    "$src/tests/prefetch_attention.inc" >"$out/linked.sha256"
g++ -O2 -DNDEBUG -std=c++17 -march=x86-64-v3 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 \
    -I"$src/tests" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/partial.cpp" \
    -Wl,-z,noexecstack -Wl,--start-group "${archives[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/partial"
sha256sum "$out/partial" >>"$out/linked.sha256"

count=0
total=0
selected=0
check() {
    local name=$1 mode=$2 paired=$((active*$3)) hints=$((active*$4))
    shift 4
    local log="$out/$name.log" chunks=15 hits=$((3*paired))
    env -i PATH="$PATH" LC_ALL=C LLMCPU_TRACE=1 LLMCPU_AVX512=512 LLMCPU_STOCK=0 \
        "$@" "$out/partial" "$mode" >"$log" 2>&1 || { tail -20 "$log"; exit 1; }
    local expected=()
    if ((paired));then expected+=('llmcpu paired KV AVX-512');fi
    if ((hints));then expected+=('llmcpu paired KV prefetch AVX-512');fi
    if ((paired));then expected+=('llmcpu paired KV four queries AVX-512');fi
    case "$mode" in
        range)
            chunks=300; hits=$((24*paired))
            expected+=("Four-query KV matched all $chunks chunks, $hits used AVX-512.") ;;
        other)
            chunks=45
            for shape in 32/4 32/16 64/8;do
                expected+=("$shape KV layout 0 matched all 15 chunks, 0 used AVX-512.")
            done ;;
        [0-3])
            expected+=("32/8 KV layout $mode matched all $chunks chunks, $hits used AVX-512.") ;;
        *) exit 2 ;;
    esac
    grep -E '^(llmcpu (paired|grouped) KV|Four-query KV|[0-9]+/[0-9]+ KV layout)' "$log" |
        cmp - <(printf '%s\n' "${expected[@]}") || { cat "$log"; exit 1; }
    echo "PASS $name chunks=$chunks selected=$hits prefetch=$hints"
    total=$((total+chunks))
    count=$((count+1))
    selected=$((selected+hits))
}

all=(LLMCPU_KV512=1 LLMCPU_KV512_LONG=1 LLMCPU_KV512_PREFETCH=1)
check ordinary range 1 0 LLMCPU_KV512=1
check hinted range 1 1 "${all[@]}"
check other other 0 0 "${all[@]}"
for layout in 0 1 2 3;do
    check "layout-$layout" "$layout" 1 "$((layout==0))" "${all[@]}"
done
check invalid-hint 0 1 0 LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=01
check alone 0 0 0 LLMCPU_KV512_LONG=1 LLMCPU_KV512_PREFETCH=1
for flag in KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1; do
    check "$flag" 0 0 0 "${all[@]}" "LLMCPU_$flag"
done
test "$count" = 16 && test "$total" = 840 && test "$selected" = "$((63*active))" || exit 1
sha256sum -c --quiet "$out/linked.sha256"
(cd "$out" && sha256sum linked.sha256 *.log >receipts.sha256)
echo "PASS $count isolated processes, $total worker chunks, $selected selected"
