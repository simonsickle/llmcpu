# AVX2 dispatch under Haswell emulation

[Transcript](haswell.txt) · [Build receipt](../build.json) · [Model comparison](../summary.md)

Both runs used the same Linux `check-kquants` executable as the model study. QEMU exposed a Haswell CPU without VNNI or AVX-512. The only change between launches was `LLMCPU_Q4_RAW_BATCH`. No environment variable forced the processor features.

Both settings matched the stock Q4_K implementation in 36 GGML graphs. Both also matched the tiled FP32 results with padded rows, extreme sums and partial tiles. Only the second launch printed `llmcpu Q4_K raw rows AVX2`. Neither printed a VNNI or AVX-512 marker. This checks instruction selection and numerical results. QEMU timings cannot establish hardware performance.

## Verify the transcript

The first line identifies QEMU. Lines two and three give the two executable hashes. These checks need Python 3.11 or newer and the parent study's build record.

~~~sh
sha256sum -c SHA256SUMS
python3 -BS verify.py
~~~

## Repeat with the same CPU selection

Build the [study revision](../README.md#repeat-on-linux), install the Linux user-mode `qemu-x86_64` interpreter and set `s` to the source directory. The interpreter's version and the checker's hash may differ after rebuilding. The recorded run used Linux CPU 1. Choose an available CPU on your own machine.

~~~bash
set -euo pipefail
e=$(command -v qemu-x86_64)
b="$s/build/linux/bin/check-kquants"
for mode in 0 1; do
    taskset -c 1 env -i PATH="$PATH" LC_ALL=C LLMCPU_TRACE=1 LLMCPU_STOCK=0 \
        LLMCPU_Q4_RAW_BATCH="$mode" "$e" -cpu Haswell,-hle,-rtm "$b" --raw-q4
done
~~~
