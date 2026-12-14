"""Lossless conversion for the tied Qwen2.5 Instruct BF16 checkpoints.

Use gguf-py from the llama.cpp build being compared. No Torch dependency.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import gguf
import numpy as np


def convert(folder, output):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if (config["model_type"] != "qwen2" or not config["tie_word_embeddings"]
            or config["use_sliding_window"] or config["hidden_act"] != "silu"):
        raise ValueError("Expected tied, dense Qwen2.5")
    tensors = {}
    sources = [folder / "model.safetensors"]
    if not sources[0].exists():
        sources = sorted(folder.glob("model-*-of-*.safetensors"))
    if not sources:
        raise FileNotFoundError(f"No model weights in {folder}")
    for source in sources:
        with source.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            if size > 16 << 20:
                raise ValueError("Invalid header size")
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        for key, info in header.items():
            if key in tensors:
                raise ValueError("Duplicate tensor " + key)
            tensors[key] = (source, 8 + size, info)
    w = gguf.GGUFWriter(output, "qwen2")
    d, h, n = (config[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers"))
    heads, kh = config["num_attention_heads"], config["num_key_value_heads"]
    kv = d // heads * kh
    vocab = config["vocab_size"]
    w.add_name("Qwen2.5-" + {896: "0.5", 1536: "1.5", 2048: "3"}[d] + "B-Instruct")
    w.add_context_length(config["max_position_embeddings"])
    w.add_embedding_length(d)
    w.add_block_count(n)
    w.add_feed_forward_length(h)
    w.add_head_count(heads)
    w.add_head_count_kv(kh)
    w.add_layer_norm_rms_eps(config["rms_norm_eps"])
    w.add_rope_dimension_count(d // heads)
    w.add_rope_freq_base(config["rope_theta"])
    w.add_file_type(int(gguf.LlamaFileType.MOSTLY_BF16))
    tokenizer = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
    pieces = [f"[PAD{i}]" for i in range(vocab)]
    types = [4] * vocab
    for s, idx in tokenizer["model"]["vocab"].items():
        pieces[idx], types[idx] = s, 1
    for t in tokenizer["added_tokens"]:
        pieces[t["id"]] = t["content"]
        types[t["id"]] = 3 if t["special"] else 4
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(pieces)
    w.add_token_types(types)
    w.add_token_merges([" ".join(m) if isinstance(m, list) else m
                        for m in tokenizer["model"]["merges"]])
    w.add_eos_token_id(config["eos_token_id"])
    w.add_bos_token_id(config["bos_token_id"])
    w.add_add_bos_token(False)
    w.add_pad_token_id(151643)
    w.add_chat_template(json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"])

    def put(key, name, shape):
        source, offset, info = tensors.pop(key)
        a, b = info["data_offsets"]
        if (info["dtype"] != "BF16" or tuple(info["shape"]) != shape
                or a < 0 or b-a != 2 * int(np.prod(shape))):
            raise ValueError("Unexpected shape or precision for " + key)
        u = np.memmap(source, "<u2", mode="r", offset=offset+a, shape=shape)
        if len(shape) == 1:
            w.add_tensor(name, (u.astype("<u4") << 16).view("<f4"))
        else:
            w.add_tensor(name, u, raw_dtype=gguf.GGMLQuantizationType.BF16)

    put("model.embed_tokens.weight", "token_embd.weight", (vocab, d))
    for i in range(n):
        for key, name, shape in (
            ("input_layernorm", "attn_norm", (d,)),
            ("self_attn.q_proj", "attn_q", (d, d)),
            ("self_attn.k_proj", "attn_k", (kv, d)),
            ("self_attn.v_proj", "attn_v", (kv, d)),
            ("self_attn.o_proj", "attn_output", (d, d)),
            ("post_attention_layernorm", "ffn_norm", (d,)),
            ("mlp.gate_proj", "ffn_gate", (h, d)),
            ("mlp.up_proj", "ffn_up", (h, d)),
            ("mlp.down_proj", "ffn_down", (d, h)),
        ):
            src, dst = f"model.layers.{i}.{key}.", f"blk.{i}.{name}."
            put(src + "weight", dst + "weight", shape)
            if name in {"attn_q", "attn_k", "attn_v"}:
                put(src + "bias", dst + "bias", (shape[0],))
    put("model.norm.weight", "output_norm.weight", (d,))
    if tensors:
        raise ValueError("Unconverted tensors")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    dest = args.folder / "bf16.gguf"
    if dest.exists():
        parser.error(f"Output exists: {dest}")
    tmp = dest.with_suffix(".gguf.part")
    convert(args.folder, tmp)
    tmp.replace(dest)
    with dest.open("rb") as f:
        print(hashlib.file_digest(f, "sha256").hexdigest(), dest)
