#!/usr/bin/env bash
# A fresh build from the public patches. Never touch an earlier experiment's build tree.
set -euo pipefail
source .venv/bin/activate
export TMPDIR=/dev/shm JOBS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p="$PWD/results/desktop"
r="$PWD/local-runs/slot95/fresh"
j="$PWD/local-runs/slot95/four95"
w=/dev/shm/full95
case "$1" in
   normal)
     out="$w/src/build/linux"; flags=(); count=1; name=normal
     test ! -e "$w" && test ! -e "$r" || exit 2
     mkdir -p "$r"
     ;;
   restricted)
     out="$w/src/build/desktop-avx2"; flags=(--test-avx2); count=0; name=restricted
     test -e "$r/normal-ok" && test ! -e "$out" || exit 2
     ;;
   *) exit 2;;
esac
echo "$$" > "$r/$name-pid"
date -u
s=$w/src
if [[ $name == normal ]];then
    bash "$p/kv-wide/hint/integrated/rebuild.sh" "$w"
    for k in kv-wide/long avx512/windows-paired kv-wide/four;do
        gzip -dc "$p/$k/release.patch.gz" | patch -d "$s" -p1 -F0 --batch --forward -s
    done
    ln -s "$PWD/.deps" "$s/.deps"
    ln -s "$PWD/results" "$s/results"
    ln -s "$PWD/models" "$s/models"
fi
python3 -BS "$p/kv-wide/four/check.py" --source "$s"
(cd "$s" && sha256sum -c --quiet "$j/after.sha256" && bash scripts/build_desktop.sh --offline "${flags[@]}")
echo "Finished normal launcher self-test for $name";date -u
(cd "$out" && sha256sum bin/{llama-server,check-kquants,check-desktop-logits} llama/ggml/src/libggml{,-cpu,-base}.a) >"$r/$name.sha256"
if [[ "$name" == normal ]];then (cd "$out" && sha256sum bin/{llama-bench,pack-palette,fit-screen}) >>"$r/$name.sha256";fi
for mode in plain everything fallback;do
  opts=(LLMCPU_STOCK=0)
  used=$count
  case "$mode" in
    plain) used=0;;
    everything) opts+=(LLMCPU_KV512=1 LLMCPU_KV512_LONG=1 LLMCPU_KV512_PREFETCH=1);;
    fallback) used=0; opts+=(LLMCPU_KV512=1 LLMCPU_KV512_LONG=1 LLMCPU_KV512_PREFETCH=1 LLMCPU_AVX512=0 LLMCPU_VNNI=0);;
  esac
  log="$r/$name-$mode.log"
  env -i PATH="$PATH" TMPDIR=/dev/shm LC_ALL=C "${opts[@]}" "$out/bin/check-kquants" >"$log" 2>&1 || { tail -24 "$log" ;exit 1; }
  grep -Fx "Paired KV matched all 180 chunks, $((50*used)) used AVX-512." "$log"
  grep -Fx "Long KV matched all 270 chunks, $((100*used)) used AVX-512." "$log"
  grep -Fx "Four-query KV matched all 300 chunks, $((24*used)) used AVX-512." "$log"
  for i in 0 1 2 3;do
    grep -Fx "KV layout $i matched all 15 chunks, $((10*used)) used AVX-512." "$log"
    grep -Fx "32/8 KV layout $i matched all 15 chunks, $((3*used)) used AVX-512." "$log"
  done
  for shape in 32/4 32/16 64/8;do grep -Fx "$shape KV layout 0 matched all 15 chunks, 0 used AVX-512." "$log";done
done
if [[ "$name" == normal ]];then kind=wide;else kind=restricted;fi
bash "$p/kv-wide/four/guard.sh" "$s" "$out" "$w/guard-$name" "$kind"
(cd "$w/guard-$name" && sha256sum --quiet -c receipts.sha256)
(cd "$out" && sha256sum --quiet -c "$r/$name.sha256")
python3 -BS "$p/kv-wide/four/check.py" --source "$s"
"$out/bin/llama-server" --version
touch "$r/$name-ok"
echo "PASS $name complete rebuild"; date -u
