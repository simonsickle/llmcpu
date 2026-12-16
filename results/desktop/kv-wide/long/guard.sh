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
(cd "$src" && sha256sum --quiet -c "$d/after.sha256")
mkdir -p "$out"
g=.deps/llama.cpp/ggml
lib="$build/llama/ggml/src"
archives=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
sha256sum "${archives[@]}" "$d/partial.cpp" "$d/guard.sh" "$d/after.sha256" \
    "$src/tests/prefetch_attention.inc" >"$out/linked.sha256"
g++ -O2 -DNDEBUG -std=c++17 -march=x86-64-v3 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 \
    -I"$src/tests" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/partial.cpp" \
    -Wl,--start-group "${archives[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/partial"
sha256sum "$out/partial" >>"$out/linked.sha256"

count=0
total=0
check() {
    local name=$1 range=$2 paired=$((active*$3)) hints=$((active*$4))
    shift 4
    local log="$out/$name.log" marker=Long chunks=15 selected=10 extended=$paired
    case "$range" in
        short) marker=Paired; chunks=180; selected=50; extended=0 ;;
        long) chunks=270; selected=100 ;;
    esac
    env -i PATH="$PATH" LC_ALL=C LLMCPU_TRACE=1 LLMCPU_AVX512=512 LLMCPU_STOCK=0 \
        "$@" "$out/partial" "$range" >"$log" 2>&1 || { tail -20 "$log"; exit 1; }
    local expected=()
    if ((paired));then expected+=('llmcpu paired KV AVX-512');fi
    if ((hints));then expected+=('llmcpu paired KV prefetch AVX-512');fi
    if ((extended));then expected+=('llmcpu paired KV long AVX-512');fi
    expected+=("$marker KV matched all $chunks chunks, $((selected*paired)) used AVX-512.")
    grep -E '^(llmcpu (paired|grouped) KV|Paired KV|Long KV)' "$log" |
        cmp - <(printf '%s\n' "${expected[@]}") || { cat "$log"; exit 1; }
    echo "PASS $name wide=$paired prefetch=$hints long=$extended"
    total=$((total+chunks))
    count=$((count+1))
}

base=(LLMCPU_KV512=1)
both=("${base[@]}" LLMCPU_KV512_LONG=1)
all=("${both[@]}" LLMCPU_KV512_PREFETCH=1)
check ordinary short 1 0 "${base[@]}"
check ordinary-all short 1 1 "${all[@]}"
check old-limit long 0 0 "${base[@]}" LLMCPU_KV512_PREFETCH=1
check extended long 1 0 "${both[@]}"
check hinted long 1 1 "${all[@]}"
check invalid-hint long 1 0 "${both[@]}" LLMCPU_KV512_PREFETCH=01
for layout in 1 2 3; do check "layout-$layout" "$layout" 1 0 "${all[@]}"; done
for flag in 0 01 true; do
    check "long-$flag" 1 0 0 "${base[@]}" LLMCPU_KV512_PREFETCH=1 "LLMCPU_KV512_LONG=$flag"
done
check alone 1 0 0 LLMCPU_KV512_LONG=1
for flag in KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1; do
    check "$flag" 1 0 0 "${all[@]}" "LLMCPU_$flag"
done
test "$count" = 20 && test "$total" = 1650 || exit 1
(cd "$src" && sha256sum --quiet -c "$d/after.sha256")
sha256sum -c --quiet "$out/linked.sha256"
(cd "$out" && sha256sum linked.sha256 *.log >receipts.sha256)
echo "PASS $count isolated processes, $total worker chunks"
