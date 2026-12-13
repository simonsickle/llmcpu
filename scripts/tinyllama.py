"""Convert TinyLlama-1.1B-Chat-v1.0 BF16 to llama2.c's legacy FP32 format."""
import json
import struct
import sys
from pathlib import Path

import numpy as np

D, H, L, HEADS, KV, VOCAB, SEQ = 2048, 5632, 22, 32, 4, 32000, 2048
HEAD = D // HEADS


def convert(source, destination):
    with source.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        if length > 16 << 20:
            raise ValueError("Invalid header")
        tensors = json.loads(f.read(length))
    start = length + 8
    with destination.open("xb") as out:
        out.write(struct.pack("<7i", D, H, L, HEADS, KV, -VOCAB, SEQ))

        def tensor(name, shape, heads=0):
            item = tensors[name + ".weight"]
            lo, hi = item["data_offsets"]
            if (item["dtype"] != "BF16" or item["shape"] != list(shape)
                    or hi-lo != 2*int(np.prod(shape)) or lo < 0):
                raise ValueError("Unexpected tensor " + name)
            raw = np.memmap(source, dtype="<u2", mode="r", offset=start+lo, shape=shape)
            data = raw.astype("<u4")
            data <<= 16
            if heads:
                # HF splits each RoPE head into real and imaginary halves.
                data = data.reshape(heads, 2, HEAD//2, D).swapaxes(1, 2).copy()
            data.tofile(out)

        tensor("model.embed_tokens", (VOCAB, D))
        for key, shape, heads in [
            ("input_layernorm", (D,), 0),
            ("self_attn.q_proj", (D, D), HEADS),
            ("self_attn.k_proj", (KV*HEAD, D), KV),
            ("self_attn.v_proj", (KV*HEAD, D), 0),
            ("self_attn.o_proj", (D, D), 0),
            ("post_attention_layernorm", (D,), 0),
            ("mlp.gate_proj", (H, D), 0),
            ("mlp.down_proj", (D, H), 0),
            ("mlp.up_proj", (H, D), 0),
        ]:
            for layer in range(L):
                tensor(f"model.layers.{layer}.{key}", shape, heads)
        tensor("model.norm", (D,))
        out.write(bytes(SEQ*HEAD*4))  # reserved RoPE table
        tensor("lm_head", (VOCAB, D))


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
