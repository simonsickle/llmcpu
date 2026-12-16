# Why a multi-token Granite prompt can fuse one layer

The first version of the coverage check expected 96 fused layers for an eight-token prefix and four decode positions. The trace had 97. The leading event was block 23. The output byte comparison against upstream had already completed. The first check rejected the run because its expected execution schedule was incomplete.

The following source paths are pinned by run.py.

1. The [logit checker](../../../../../tests/desktop_logits.cpp#L181-L214) splits the prefix into chunks of at most 256. Within each prefix chunk only the last position requests logits. In the continuation all positions request logits.
2. [Granite MoE uses the Granite graph](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/models.h#L2048-L2055). [The output-index input](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-graph.cpp#L368-L394) gathers the positions requested for logits.
3. The [last layer](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/granite.cpp#L165-L180) gathers both attention and residual rows by those indices before constructing the FFN. A multi-token prompt chunk therefore reaches the final FFN with exactly one row. Blocks 0–22 still see the entire chunk.
4. The pinned [Q4_K_M selection](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-quant.cpp#L685-L708) uses [layer numbers](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/llama-quant.cpp#L522-L542) to assign Q6_K down weights in blocks 0, 1, 2, 5, 8, 11, 14, 17, 20, 21, 22 and 23. The remaining down weights use Q4_K. The expected marker list fixes the worker count, type, block number and full tensor name.

| Prefix | Prefix chunks | Decode positions | Prefix markers | Decode markers | Total |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | 8 | 4 | 1 | 96 | 97 |
| 15 | 15 | 32 | 1 | 768 | 769 |
| 128 | 128 | 32 | 1 | 768 | 769 |
| 509 | 256, 253 | 32 | 2 | 768 | 770 |

Each proof also repeats the same prefix with two continuation IDs in one call. Both positions request logits in that call. Every FFN in the continuation sees two inputs, leaving only the prefix block-23 events. The driver requires that complete independent trace to equal the leading marker sequence of the singleton replay. It separately checks both arms against the upstream two-position execution. The batched and singleton executions may have different rounding, so each has its own reference stream.

The coverage requirement checks the complete ordered list. A missing, duplicate, reordered or unexpected marker fails. The prefix events are counted separately and never enter measured singleton intervals.
