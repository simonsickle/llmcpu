#!/bin/bash
# Pass llama.cpp source directory, model basename, temporary directory.
set -euo pipefail
root=$1
name=$2
dir=$3
bin=$root/build/bin
case $name in
  stories15M) steps=128; threads=1;;
  stories110M) steps=96; threads=4;;
  tinyllama) steps=32; threads=4;;
  *) exit 1;;
esac
mkdir -p "$dir" results
PYTHONPATH="$root/gguf-py:${PYTHONPATH:-}" python3 scripts/to_gguf.py "models/$name.bin" models/tokenizer.bin "$dir/$name.gguf"
for quant in q8_0 q4_0; do
    "$bin/llama-quantize" --pure "$dir/$name.gguf" "$dir/$name-$quant.gguf" "$quant" 4 > "$dir/$name-$quant.log" 2>&1
    "$bin/llama-bench" -m "$dir/$name-$quant.gguf" -t "$threads" -ngl 0 -p 0 -n "$steps" -r 5 -o json |
        tee "results/$name-$quant.json"
done
