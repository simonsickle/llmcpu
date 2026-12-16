#!/usr/bin/env bash
# From the checkout root, after building the patched ggml-cpu and ggml.
set -euo pipefail
export LC_ALL=C
d=$(cd "$(dirname "$0")" && pwd)
src=$1
build=$2
out=$3
case "$4" in
    wide) active=1 ;;
    restricted) active=0 ;;
    *) echo 'expected wide or restricted' >&2; exit 2 ;;
esac
test ! -e "$out" && test ! -L "$out" || exit 2
(cd "$src" && sha256sum -c --quiet "$d/after.sha256")
mkdir -p "$out"
g=.deps/llama.cpp/ggml
lib="$build/llama/ggml/src"
archives=("$lib/libggml-cpu.a" "$lib/libggml.a" "$lib/libggml-base.a")
sha256sum "${archives[@]}" "$d/partial.cpp" "$d/guard.sh" >"$out/linked.sha256"
g++ -O2 -DNDEBUG -std=c++17 -march=x86-64-v3 -DGGML_USE_CPU -DGGML_SCHED_MAX_COPIES=4 \
    -I"$src/tests" -I"$g/include" -I"$g/src" -I"$g/src/ggml-cpu" "$d/partial.cpp" \
    -Wl,--start-group "${archives[@]}" -Wl,--end-group -pthread -ldl -lm -o "$out/partial"
sha256sum "$out/partial" >>"$out/linked.sha256"

# Inspect the reachable specializations in the linked executable.
objdump -d -C --no-show-raw-insn "$out/partial" | awk '
  /^[[:xdigit:]]+ </ {show=($0~/::kv512::(scores|values)<(true|false)>/)}
  show {print}' >"$out/kernels.txt"
if ((active));then
    awk '
      /^[[:xdigit:]]+ </ {
        fn=($0~/::scores</?"scores":"values") ($0~/<true>/?"_on":"_off")
        seen[fn]++
      }
      /prefetcht0/ {prefetch[fn]++}
      /vfmadd[0-9]+ps.*zmm/ {fmadd[fn]++}
      END {
        if (length(seen)!=4) exit 1
        for (k in seen) {
          if (!(k in fmadd) || ((k in prefetch)!=(k~/_on$/))) exit 1
        }
      }
    ' "$out/kernels.txt"
else
    test ! -s "$out/kernels.txt"
fi

check() {
    local name=$1 layout=$2 wide=$3 hints=$4
    shift 4
    local log="$out/$name.log"
    env -i PATH="$PATH" LC_ALL=C LLMCPU_TRACE=1 LLMCPU_AVX512=512 LLMCPU_STOCK=0 \
        "$@" "$out/partial" "$layout" >"$log" 2>&1 || { tail -20 "$log"; exit 1; }
    # Both markers are emitted once per process. Check order as well.
    awk -v w="$wide" -v h="$hints" '
      /^llmcpu paired KV/ {
        if (++n==1 && w && $0=="llmcpu paired KV AVX-512") next
        if (n==2 && h && $0=="llmcpu paired KV prefetch AVX-512") next
        bad=1
      }
      END {if (bad || n!=w+h) exit 1}
    ' "$log" || { cat "$log"; exit 1; }
    local layouts=("$layout")
    if [[ "$layout" == all ]];then
        layouts=(0 1 2 3)
        grep -Fxq "Paired KV matched all 180 chunks, $((50*wide)) used AVX-512." "$log"
    fi
    for l in "${layouts[@]}";do
        grep -Fxq "KV layout $l matched all 15 chunks, $((10*wide)) used AVX-512." "$log"
    done
    echo "PASS $name wide=$wide prefetch=$hints"
}
on=(LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1)
check reference all 0 0
check original all "$active" 0 LLMCPU_KV512=1
check requested all "$active" "$active" "${on[@]}"
check alone 0 0 0 LLMCPU_KV512_PREFETCH=1
for layout in 0 1 2 3;do
    check "layout-$layout" "$layout" "$active" "$((active && layout==0))" "${on[@]}"
done
for flag in 0 01 true;do
    check "invalid-$flag" 0 "$active" 0 LLMCPU_KV512=1 "LLMCPU_KV512_PREFETCH=$flag"
done
for flag in KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1;do
    check "$flag" 0 0 0 "${on[@]}" "LLMCPU_$flag"
done
(cd "$src" && sha256sum -c --quiet "$d/after.sha256")
sha256sum -c --quiet "$out/linked.sha256"
(cd "$out" && sha256sum linked.sha256 kernels.txt *.log >receipts.sha256)
echo "PASS 18 isolated processes, 945 worker chunks"
