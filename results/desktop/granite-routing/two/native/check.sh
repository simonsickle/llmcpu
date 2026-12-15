#!/usr/bin/env bash
# All processes use a fresh set of llmcpu environment variables.
set -euo pipefail
g=$1
test ! -e "$g/active2.log" && test ! -e "$g/active3.log" && test ! -e "$g/active4.log" || exit 1
sha256sum -c "$g/guard.sha256"
for workers in 2 3 4;do
env -i PATH="$PATH" LLMCPU_GRANITE_ROWS=1 LLMCPU_STOCK=0 LLMCPU_TRACE=1 \
    "$g/guard" "$workers" 2>&1 |tee "$g/active$workers.log"
for name in Q4_K Q4_Kx8 Q6_K;do
  grep -qFx "llmcpu Granite $name rows AVX-512 VNNI" "$g/active$workers.log"
done
for key in LLMCPU_STOCK=1 LLMCPU_AVX512=0 LLMCPU_AVX512=256 LLMCPU_VNNI=0 LLMCPU_NO_PAIRS=1 \
           LLMCPU_DIRECT_Q4=1 LLMCPU_DIRECT_RAW=1 LLMCPU_GRANITE_ROWS=0 LLMCPU_GRANITE_ROWS=01 \
           LLMCPU_GRANITE_ROWS=1x LLMCPU_GRANITE_ROWS=;do
    echo "$key"
    env -i PATH="$PATH" LLMCPU_GRANITE_ROWS=1 LLMCPU_STOCK=0 "$key" "$g/guard" "$workers" disabled
done
env -i PATH="$PATH" LLMCPU_STOCK=0 "$g/guard" "$workers" disabled
env -i PATH="$PATH" LLMCPU_GRANITE_ROWS=1 "$g/guard" "$workers" disabled
done
sha256sum -c "$g/guard.sha256"
