# What remains after quantization

The [sample](../../scripts/profile_codes.py) reads stored integer codes without converting weights to floating point. It groups tensors by role and format. For each group it samples up to eight evenly spaced layers, then 16 evenly spaced runs of 32 consecutive blocks per tensor. Only groups of at least 128 MiB inside layers or the output projection appear. Group size includes all layers and experts. A token may use only a fraction of those bytes.

Entropy is the empirical mean bit cost of an ideal code using one frequency distribution per group. Huffman counts the bits of an optimal binary prefix code for that same histogram. Savings include the unchanged block headers. Both estimates omit tables, padding, indices and decompression time. They measure one coding model on a sample. Local dictionaries and correlations can give different results.

| Model | Matrix | Format | Group MiB | Sample weights | Entropy | Huffman | Ideal saved | Huffman saved |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen4 | ffn_down_exps | Q4_K | 5,760.0 | 1,048,576 | 3.859 | 3.897 | 3.12% | 2.28% |
| qwen4 | ffn_gate_exps | Q4_K | 5,760.0 | 1,048,576 | 3.857 | 3.896 | 3.17% | 2.32% |
| qwen4 | ffn_up_exps | Q4_K | 5,760.0 | 1,048,576 | 3.858 | 3.895 | 3.17% | 2.33% |
| qwen4 | attn_qkv_gate | Q8_0 | 765.0 | 131,072 | 7.509 | 7.538 | 5.77% | 5.44% |
| qwen4 | output | Q8_0 | 515.3 | 16,384 | 7.629 | 7.651 | 4.36% | 4.11% |
| qwen4 | ssm_out | Q8_0 | 255.0 | 131,072 | 7.605 | 7.625 | 4.64% | 4.41% |
| qwen4 | attn_q | Q8_0 | 170.0 | 131,072 | 7.514 | 7.541 | 5.71% | 5.40% |
| inkling2 | ffn_gate_up_exps | Q4_K | 8,748.0 | 1,048,576 | 3.845 | 3.885 | 3.45% | 2.55% |
| inkling2 | ffn_down_exps | Q8_0 | 4,131.0 | 131,072 | 6.536 | 6.561 | 17.22% | 16.94% |
| inkling2 | ffn_down_exps | Q5_0 | 2,673.0 | 131,072 | 4.589 | 4.610 | 7.47% | 7.09% |
| inkling2 | output | Q6_K | 362.3 | 131,072 | 5.803 | 5.840 | 3.00% | 2.44% |
| qwen38 | ffn_gate | Q4_K | 3,107.8 | 1,048,576 | 3.865 | 3.903 | 3.00% | 2.16% |
| qwen38 | ffn_up | Q4_K | 3,107.8 | 1,048,576 | 3.863 | 3.901 | 3.05% | 2.19% |
| qwen38 | ffn_down | Q6_K | 2,301.0 | 1,048,576 | 5.787 | 5.821 | 3.25% | 2.73% |
| qwen38 | ffn_down | Q4_K | 1,530.0 | 1,048,576 | 3.862 | 3.900 | 3.06% | 2.21% |
| qwen38 | output | Q6_K | 994.6 | 131,072 | 5.787 | 5.820 | 3.25% | 2.74% |
| qwen38 | attn_qkv | Q6_K | 984.4 | 1,048,576 | 5.787 | 5.821 | 3.25% | 2.73% |
| qwen38 | attn_gate | Q4_K | 810.0 | 1,048,576 | 3.863 | 3.901 | 3.05% | 2.20% |
| qwen38 | ssm_out | Q4_K | 810.0 | 1,048,576 | 3.860 | 3.898 | 3.10% | 2.26% |
| qwen38 | attn_qkv | Q4_K | 675.0 | 1,048,576 | 3.862 | 3.899 | 3.07% | 2.23% |
| qwen38 | attn_q | Q4_K | 573.8 | 1,048,576 | 3.862 | 3.901 | 3.07% | 2.21% |
| qwen38 | attn_output | Q4_K | 286.9 | 1,048,576 | 3.857 | 3.895 | 3.17% | 2.34% |
