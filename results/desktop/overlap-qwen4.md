# Two CPU sessions on the same cores

qwen4 with 8 → 3 and 12 → 3 tokens. Each mode ran 2 times in alternating order. All input and output token IDs matched by request. These are warm servers with prompt reuse and idle polling disabled.

Serial sends the second request after the first stream finishes. Shared starts both at once and lets the servers take turns running each multi-worker graph. Separate starts both at once in different groups. The pair ends when both final events have arrived. The individual times start when each client sends its request.

| Mode | First token A / B ms | Decode A / B tok/s | End A / B s | Pair s | Pair range s | Combined tok/s |
|---|---:|---:|---:|---:|---:|---:|
| serial | 134.5 / 158.2 | 19.36 / 18.33 | 0.239 / 0.269 | 0.508 | 0.490–0.526 | 11.81 |
| shared | 120.4 / 257.6 | 7.24 / 12.70 | 0.399 / 0.415 | 0.415 | 0.409–0.421 | 14.45 |
| separate | 41293.8 / 42100.9 | 0.15 / 0.15 | 55.129 / 55.143 | 55.143 | 14.377–95.908 | 0.11 |
