#!/usr/bin/env bash
# All processes use a fresh set of llmcpu environment variables.
set -euo pipefail
g=$1
test ! -e "$g/active.log"
sha256sum -c "$g/guard.sha256"
env -i PATH="$PATH" LLMCPU_GRANITE_ROWS=1 LLMCPU_STOCK=0 LLMCPU_TRACE=1 \
    "$g/guard" 2>&1 |tee "$g/active.log"
for name in Q4_K Q4_Kx8 Q6_K;do
  grep -qFx "llmcpu Granite $name rows AVX-512 VNNI" "$g/active.log"
done
for key in LLMCPU_STOCK=1 LLMCPU_AVX512=0 LLMCPU_AVX512=256 LLMCPU_VNNI=0 LLMCPU_NO_PAIRS=1 \
           LLMCPU_DIRECT_Q4=1 LLMCPU_DIRECT_RAW=1 LLMCPU_GRANITE_ROWS=0 LLMCPU_GRANITE_ROWS=01 \
           LLMCPU_GRANITE_ROWS=1x LLMCPU_GRANITE_ROWS=;do
    echo "$key"
    env -i PATH="$PATH" LLMCPU_GRANITE_ROWS=1 LLMCPU_STOCK=0 "$key" "$g/guard" disabled
done
env -i PATH="$PATH" LLMCPU_STOCK=0 "$g/guard" disabled
env -i PATH="$PATH" LLMCPU_GRANITE_ROWS=1 "$g/guard" disabled
sha256sum -c "$g/guard.sha256"
