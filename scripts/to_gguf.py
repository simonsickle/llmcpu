"""Export legacy FP32 llama2.c weights for an independent llama-bench run."""
import struct
import argparse

import gguf
import numpy as np


def export(path, vocab, target, bf16=False):
    with open(path, 'rb') as f:
        d, h, layers, heads, kvheads, signed_v, seq = struct.unpack('<7i', f.read(28))
    v = abs(signed_v)
    hs = d // heads
    kv = hs * kvheads
    writer = gguf.GGUFWriter(target, "llama")
    writer.add_name("CPU comparison")
    writer.add_context_length(seq)
    writer.add_embedding_length(d)
    writer.add_block_count(layers)
    writer.add_feed_forward_length(h)
    writer.add_head_count(heads)
    writer.add_head_count_kv(kvheads)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(hs)
    writer.add_rope_freq_base(10000.0)
    writer.add_file_type(int(gguf.LlamaFileType.MOSTLY_BF16) if bf16 else 0)
    writer.add_tokenizer_model("llama")
    pieces, scores = [], []
    with open(vocab, 'rb') as f:
        f.read(4)
        for i in range(v):
            score, size = struct.unpack('<fi', f.read(8))
            pieces.append(f.read(size).strip(b'\n').replace(b' ', '▁'.encode()))
            scores.append(score)
    writer.add_token_list(pieces)
    writer.add_token_types([2, 3, 3] + [6]*256 + [1]*(v-259))
    writer.add_token_scores(scores)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    weights = np.memmap(path, mode='r', dtype='<f4', offset=28)
    offset = 0

    def emit(name, *shape):
        nonlocal offset
        end = offset + int(np.prod(shape))
        tensor = weights[offset:end].reshape(shape)
        if bf16 and len(shape) == 2:
            bits = tensor.view("<u4")
            if (bits & 0xffff).any():
                raise ValueError(f"{name} is not losslessly representable as BF16")
            writer.add_tensor(name + ".weight", (bits >> 16).astype("<u2"),
                              raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(name + ".weight", tensor)
        offset = end

    emit('token_embd', v, d)
    for key, shape in [
        ('attn_norm', (d,)), ('attn_q', (d, d)), ('attn_k', (kv, d)),
        ('attn_v', (kv, d)), ('attn_output', (d, d)), ('ffn_norm', (d,)),
        ('ffn_gate', (h, d)), ('ffn_down', (d, h)), ('ffn_up', (h, d)),
    ]:
        for layer in range(layers):
            emit(f'blk.{layer}.{key}', *shape)
    emit('output_norm', d)
    offset += seq*hs
    if signed_v < 0:
        emit('output', v, d)
    assert offset == weights.size
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("vocab")
    parser.add_argument("target")
    parser.add_argument("--bf16", action="store_true")
    export(**vars(parser.parse_args()))
