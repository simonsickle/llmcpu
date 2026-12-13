#!/bin/bash
# Run from project root. Optional argument selects one model.
set -euo pipefail
mkdir -p results
for name in stories15M stories110M tinyllama; do
    if [[ $# -gt 0 && $name != "$1" ]]; then continue; fi
    case $name in
      stories15M) steps=128; threads=1; prompt='Once upon a time';;
      stories110M) steps=96; threads=4; prompt='One rainy afternoon';;
      tinyllama) steps=32; threads=4; prompt=$'<|user|>\nWhat is the capital of France?\n<|assistant|>\n';;
    esac
    for mode in bench bench4; do
        build/llm "models/$name.bin" models/tokenizer.bin "$mode" "$prompt" "$steps" "$threads" 5 2>&1 |
            tee "results/$name-$mode.txt"
    done
done
