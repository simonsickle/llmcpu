set -euo pipefail
emulator=$1
program=$2
out=$3
test ! -e "$out"
mkdir -p "$out"
"$emulator" --version |head -1 > "$out/version.log"
sha256sum "$emulator" "$program" > "$out/input.sha256"
for cpu in Haswell-v2 EPYC-Rome-v4;do
  for mode in automatic requested;do
     log="$out/$cpu-$mode.log"
     flags=()
     if [[ "$mode" == requested ]];then flags=(LLMCPU_AVX512=512);fi
     env -i PATH="$PATH" LC_ALL=C LLMCPU_STOCK=0 LLMCPU_KV512=1 LLMCPU_KV512_PREFETCH=1 LLMCPU_TRACE=1 "${flags[@]}" \
       "$emulator" -cpu "$cpu" "$program" all >"$log" 2>&1 || { tail -8 "$log";exit 1; }
     if grep -qE 'llmcpu paired KV|mismatch|Failed' "$log";then cat "$log";exit 1;fi
     grep -Fxq 'Paired KV matched all 180 chunks, 0 used AVX-512.' "$log"
     for n in 0 1 2 3;do grep -Fxq "KV layout $n matched all 15 chunks, 0 used AVX-512." "$log";done
     echo "PASS $cpu $mode 240 chunks"
  done
done
sha256sum --quiet -c "$out/input.sha256"
(cd "$out" && sha256sum input.sha256 *.log > SHA256SUMS && sha256sum --quiet -c SHA256SUMS)
