# Qwen3 4B with packed prompt attention

[Method](README.md) · [Capture hashes](captures.json) · [Source change](release.patch.gz)

Both commands use mapped Q4_K_M weights and paired decoding with prefetch. A selects the decode operations manually. B uses the candidate preset and also enables wide prompt products, transposed keys and uniform mask shortcuts. Each command processed 3,264 uncached prompt tokens and produced eight tokens. Each returned `oak, ash, birch`.

[Command check](raw/q4chat104-check.json.gz) · [Console](raw/q4chat104-check.log.gz)
