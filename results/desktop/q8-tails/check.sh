#!/usr/bin/env bash
# Each dispatch policy needs a fresh process because configuration is cached.
set -euo pipefail
exe="$1/guard"
out=$2
mkdir "$out"
sha256sum "$exe" >"$out/bin.sha256"
check() {
    local name=$1 expected=$2
    shift 2
    taskset -c "${CHECK_CPU:-2}" env -i PATH="$PATH" LLMCPU_TRACE=1 LLMCPU_STOCK=0 "$@" "$exe" "$expected" \
        >"$out/$name.log" 2>&1 || { tail -20 "$out/$name.log"; exit 1; }
    grep '^PASS q8_tail=' "$out/$name.log"
    if [[ $expected = on ]]; then
        grep -Eq '^PASS q8_tail=1 matrix=[1-9][0-9]* attempts=[1-9][0-9]* accepted=[1-9][0-9]* exact=[1-9][0-9]* declines=[1-9][0-9]*$' "$out/$name.log"
        grep -Fxq 'llmcpu Q8_0 partial prompt AVX-512 VNNI' "$out/$name.log"
    else
        grep -Fxq 'PASS q8_tail=0 matrix=0 attempts=1 accepted=0 exact=0 declines=1' "$out/$name.log"
        if grep -q 'llmcpu Q8_0 partial prompt' "$out/$name.log"; then exit 1; fi
    fi
}
check prior off
check disabled off LLMCPU_Q8_TAIL=0
check malformed off LLMCPU_Q8_TAIL=01
check stock off LLMCPU_Q8_TAIL=1 LLMCPU_STOCK=1
check novnni off LLMCPU_Q8_TAIL=1 LLMCPU_VNNI=0
check narrow off LLMCPU_Q8_TAIL=1 LLMCPU_AVX512=256
check avx2 off LLMCPU_Q8_TAIL=1 LLMCPU_AVX512=0
check nopairs off LLMCPU_Q8_TAIL=1 LLMCPU_NO_PAIRS=1
check nogroups off LLMCPU_Q8_TAIL=1 LLMCPU_NO_GROUPS=1
check nooffsets off LLMCPU_Q8_TAIL=1 LLMCPU_NO_OFFSETS=1
check nosgemm off LLMCPU_Q8_TAIL=1 LLMCPU_NO_SGEMM=1
check notile off LLMCPU_Q8_TAIL=1 LLMCPU_NO_Q8_TILE16=1
check ordered off LLMCPU_Q8_TAIL=1 LLMCPU_ORDERED=1
check regroup off LLMCPU_Q8_TAIL=1 LLMCPU_BLOCK_SUM=1
check transpose4 off LLMCPU_Q8_TAIL=1 LLMCPU_Q8_TRANSPOSE=2
check transpose8 off LLMCPU_Q8_TAIL=1 LLMCPU_Q8_TRANSPOSE=64
check candidate on LLMCPU_Q8_TAIL=1
sha256sum -c "$out/bin.sha256"
