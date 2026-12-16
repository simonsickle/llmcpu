# GPT-OSS 20B current-layer reads on Linux

[Method](README.md) · [Original commands](raw/oss101-check.json.gz) · [Console log](raw/oss101-check.log.gz) · [Build and launcher hashes](launch.sha256)

The manual command and the preset loaded the original MXFP4 GGUF in streaming mode. Both received the same 5 prompt IDs and returned the same 16 greedy IDs and text. The comparison also checks the selected expert volume on each graph.

| Command | Graphs | Layers per graph | Projections per graph | Fallbacks |
| --- | ---: | ---: | ---: | ---: |
| Manual | 20 | 24 | 72 | 0 |
| Preset | 20 | 24 | 72 | 0 |

Each process first generated four warm-up tokens and then generated the 16 comparison tokens. The 20 graphs include both prompts. These checks establish routing and token agreement on one input. Loading and inference durations depend on the page cache and launch order.

Both processes used the AVX-512 VNNI Q8_0 and MXFP4 row kernels. Neither reported next-layer predictions or early router loading.

Server SHA-256 is `c46297d70b8b2ec44b45a9ada6d5548dc2f323973922def32d1d6966fb81f5b4`.

Model SHA-256 is `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901`.
