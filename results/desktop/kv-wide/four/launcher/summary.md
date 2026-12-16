# Qwen3 4B loading and attention selection

[Method](README.md) · [Server](../build.json) · [Launcher change](release.patch.gz)

The ordinary command used mapped weights. The preset used its default loading option. Within each pair, both processes reported mapped weights and matched on batch settings, output bytes, token counts and termination.

| Dispatch | Prompt IDs | Output IDs | Preset markers | Answer | Log |
| --- | ---: | ---: | ---: | --- | --- |
| [Automatic](raw/cli98-chat.json.gz) | 3,264 | 8 | 3 | <code>&quot;oak, ash, birch&quot;</code> | [Log](raw/cli98-chat.log.gz) |
| [AVX2 fallback](raw/cli98-chat-avx2.json.gz) | 3,264 | 8 | 0 | <code>&quot;oak, ash, birch&quot;</code> | [Log](raw/cli98-chat-avx2.log.gz) |
