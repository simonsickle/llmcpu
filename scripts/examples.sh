#!/bin/bash
# Compare independent greedy continuations. Run after packing both precisions.
set -euo pipefail
for question in 'What is the capital of France?' 'What is 7 plus 5?' 'Why is the sky blue?'; do
    for precision in bin q8 q4; do
        mode=auto
        if [[ $precision == bin ]]; then mode=fp32; fi
        echo "== $precision =="
        build/llm "models/tinyllama.$precision" models/tokenizer.bin "$mode" \
          $'<|user|>\n'"$question"$'\n<|assistant|>\n' 40 4
    done
done
