#!/usr/bin/env bash
# From repo root, after linking the candidate. Arguments: candidate source,
# build or archive-replacement directory, fresh output directory, wide|restricted.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
src=$1
build=$2
out=$3
case "$4" in
    wide) wide=1 ;;
    restricted) wide=0 ;;
    *) exit 2 ;;
esac
test ! -e "$out" && test ! -L "$out" || exit 2
mkdir -p "$out"
g=.deps/llama.cpp/ggml
lib="$build/llama/ggml/src"
base=results/desktop/kv-wide
libs=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
sha256sum "${libs[@]}" "$base"/{four,long}/partial.cpp "$d/guard.sh" \
    "$src/src/desktop"/{grouped_attention.inc,kv512.inc,kv512_math.inc,kv512_external.h} \
    "$src/tests"/{paired_attention.inc,prefetch_attention.inc} > "$out/linked.sha256"
for arch in four long; do
    g++ -O2 -DNDEBUG -std=c++17 -march=x86-64-v3 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 \
        -I"$src/tests" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$base/$arch/partial.cpp" \
        -Wl,-z,noexecstack -Wl,--start-group "${libs[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/$arch"
    sha256sum "$out/$arch" >> "$out/linked.sha256"
done

cases=0 total=0 paired=0 tiles=0
check() {
    local name=$1 mode=$2 active=$((wide*$3)) hints=$((wide*$4)) tiled=$((wide*$5))
    shift 5
    local exe=four log="$out/$name.log" n=15 hits=$((3*active)) label="32/8 KV layout $mode"
    local expect=()
    case "$mode" in
        range) n=300; hits=$((24*active)); label="Four-query KV" ;;
        other) n=45 ;;
        short) exe=long; n=180; hits=$((50*active)); label="Paired KV" ;;
        long) exe=long; n=270; hits=$((100*active)); label="Long KV" ;;
        [0-3]) ;;
        *) exit 2 ;;
    esac
    env -i PATH="$PATH" LC_ALL=C LLMCPU_TRACE=1 LLMCPU_STOCK=0 LLMCPU_AVX512=512 "$@" \
        "$out/$exe" "$mode" >"$log" 2>&1 || { tail -20 "$log"; exit 1; }
    if ((active)); then
        expect+=("llmcpu paired KV AVX-512")
        if ((hints)); then expect+=("llmcpu paired KV prefetch AVX-512"); fi
        if [[ "$exe" == four ]]; then expect+=("llmcpu paired KV four queries AVX-512"); fi
        if [[ "$mode" == long ]]; then expect+=("llmcpu paired KV long AVX-512"); fi
        if ((tiled)); then expect+=("llmcpu paired KV interleaved AVX-512"); fi
    fi
    if [[ "$mode" == other ]]; then
        for shape in 32/4 32/16 64/8; do
            expect+=("$shape KV layout 0 matched all 15 chunks, 0 used AVX-512.")
        done
    else
        expect+=("$label matched all $n chunks, $hits used AVX-512.")
    fi
    grep -E '^(llmcpu (paired|grouped) KV|Paired KV|Long KV|Four-query KV|[0-9]+/[0-9]+ KV layout)' "$log" |
        cmp - <(printf '%s\n' "${expect[@]}") || { cat "$log"; exit 1; }
    echo "PASS $name chunks=$n paired=$hits interleaved=$((hits*tiled)) prefetch=$hints"
    cases=$((cases+1))
    total=$((total+n))
    paired=$((paired+hits))
    tiles=$((tiles+hits*tiled))
}

pair=(LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1)
tile=(LLMCPU_KV512=1 LLMCPU_KV512_INTERLEAVE=1)
all=("${tile[@]}" LLMCPU_KV512_PREFETCH=1 LLMCPU_KV512_LONG=1)
check baseline 0 1 1 0 "${pair[@]}"
check tiled range 1 0 1 "${tile[@]}"
check hinted range 1 1 1 "${all[@]}"
check other other 0 0 0 "${all[@]}"
for i in 0 1 2 3; do check "layout-$i" "$i" 1 "$((i==0))" 1 "${all[@]}"; done
check invalid-hint 0 1 0 1 "${tile[@]}" LLMCPU_KV512_PREFETCH=01
check earlier short 1 1 0 "${all[@]}"
check extended long 1 1 0 "${all[@]}"
for flag in 0 01 true; do
    check "interleave-$flag" 0 1 1 0 "${pair[@]}" "LLMCPU_KV512_INTERLEAVE=$flag"
done
check alone 0 0 0 0 LLMCPU_KV512_INTERLEAVE=1 LLMCPU_KV512_PREFETCH=1
for flag in KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1; do
    check "$flag" 0 0 0 0 "${all[@]}" "LLMCPU_$flag"
done
test "$cases" = 22 && test "$total" = 1350 && test "$paired" = "$((225*wide))" && \
    test "$tiles" = "$((63*wide))" || exit 1
sha256sum -c --quiet "$out/linked.sha256"
(cd "$out" && sha256sum linked.sha256 *.log > receipts.sha256)
echo "PASS $cases isolated processes, $total chunks, $paired paired, $tiles interleaved"
