"""Estimate how much traffic an independent code per stored weight could save."""
import argparse
from collections import defaultdict
import heapq
import json
import math
from pathlib import Path
import re

import local
import weight_cache

# bytes, weights and payload bits per block. Leave all scales untouched.
FORMATS = {"Q4_K": (144, 256, 4), "Q5_0": (22, 32, 5), "Q6_K": (210, 256, 6), "Q8_0": (34, 32, 8)}


def symbols(kind, a):
    """Recover one code per weight. A fixed signed offset cannot change entropy."""
    import numpy as np
    size, n, _ = FORMATS[kind]
    if a.ndim != 2 or a.shape[1] != size or a.dtype != np.uint8:
        raise ValueError("Expected complete GGUF blocks")
    if kind == "Q8_0":
        return a[:, 2:]
    if kind == "Q4_K":
        low = a[:, 16:].reshape(-1, 4, 32)
        return np.stack((low & 15, low >> 4), axis=2).reshape(-1, n)
    if kind == "Q5_0":
        low = a[:, 6:]
        top = np.unpackbits(a[:, 2:6], axis=1, bitorder="little")
        return np.concatenate((low & 15, low >> 4), axis=1) | (top << 4)
    low = a[:, :128].reshape(-1, 2, 64)
    high = a[:, 128:192].reshape(-1, 2, 32)
    lo = np.concatenate((low & 15, low >> 4), axis=2)
    hi = np.concatenate([(high >> shift) & 3 for shift in (0, 2, 4, 6)], axis=2)
    return (lo | (hi << 4)).reshape(-1, n)


def estimate(kind, histogram):
    size, n, bits = FORMATS[kind]
    if len(histogram) != 1 << bits or any(type(x) is not int or x < 0 for x in histogram):
        raise ValueError("Invalid symbol histogram")
    count = sum(histogram)
    if count < n or count % n:
        raise ValueError("Invalid number of codes")
    probs = [x/count for x in histogram if x]
    entropy = -sum(p*math.log2(p) for p in probs)
    # Merging two Huffman subtrees increases the path length of every
    # leaf by one. The sum of merge weights is the payload size in bits.
    heap = [x for x in histogram if x]
    heapq.heapify(heap)
    cost = 0
    while len(heap)>1:
        merged = heapq.heappop(heap)+heapq.heappop(heap)
        cost += merged
        heapq.heappush(heap, merged)
    return dict(weights=count, entropy=entropy, huffman=cost/count,
                ideal_saving=(bits-entropy)*n/(8*size), huffman_saving=(bits-cost/count)*n/(8*size))


def sample(name, minimum_mib, layers=8, stripes=16, run=32):
    import gguf
    import numpy as np
    model = local.resolve_model(name)
    groups = defaultdict(list)
    for path in weight_cache.shards(model):
        reader = gguf.GGUFReader(path)
        for t in reader.tensors:
            kind = t.tensor_type.name
            if kind in FORMATS and (t.name.startswith("blk.") or t.name=="output.weight"):
                role = re.sub(r"^blk\.\d+\.", "", t.name).removesuffix(".weight")
                groups[(kind, role)].append(t)
    result = dict(model=name, gguf=model.name, layers=layers, stripes=stripes, run=run,
                  minimum_mib=minimum_mib, matrices=[])
    for (kind, role), tensors in sorted(groups.items()):
        total = sum(int(t.n_bytes) for t in tensors)
        if total < minimum_mib*2**20:
            continue
        size, n, bits = FORMATS[kind]
        hist = np.zeros(1<<bits, dtype=np.int64)
        picked = []
        layers_sorted = sorted(tensors, key=lambda t: int(t.name.split(".")[1]) if t.name.startswith("blk.") else 0)
        for index in np.linspace(0, len(tensors)-1, min(layers, len(tensors)), dtype=int):
            t = layers_sorted[index]
            a = t.data.reshape(-1, size)
            width = min(run, len(a))
            start = np.linspace(0, len(a)-width, min(stripes, len(a)//width), dtype=int)
            blocks = a[start[:, None]+np.arange(width)].reshape(-1, size)
            codes = symbols(kind, blocks)
            if codes.shape != (len(blocks), n):
                raise ValueError("Lost a block")
            hist += np.bincount(codes.ravel(), minlength=len(hist))
            picked.append(t.name)
        row = dict(role=role, kind=kind, total_bytes=total, tensors=len(tensors), sampled=picked,
                   histogram=hist.tolist())
        result["matrices"].append(row)
        stats = estimate(kind, row["histogram"])
        print(name, role, kind, stats["weights"], f"{stats['entropy']:.4f} bits", flush=True)
    if not result["matrices"]:
        raise ValueError("No matching tensors")
    return result


def report(records):
    lines = ["# What remains after quantization", "",
             "The [sample](../../scripts/profile_codes.py) reads stored integer codes without converting "
             "weights to floating point. It groups tensors by role and format. For each group it samples "
             "up to eight evenly spaced layers, then 16 evenly spaced runs of 32 consecutive blocks "
             "per tensor. Only groups of at least 128 MiB inside layers or the output projection appear. "
             "Group size includes all layers and experts. A token may use only a fraction of those bytes.", "",
             "Entropy is the empirical mean bit cost of an ideal code using one frequency distribution per "
             "group. Huffman counts the bits of an optimal binary prefix code for that same histogram. "
             "Savings include the unchanged block headers. Both estimates omit tables, padding, indices "
             "and decompression time. They measure one coding model on a sample. Local dictionaries and "
             "correlations can give different results.", "",
             "| Model | Matrix | Format | Group MiB | Sample weights | Entropy | Huffman | Ideal saved | Huffman saved |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    seen = set()
    for record in records:
        name = record["model"]
        if (name in seen or record["gguf"] != local.MODELS[name] or
                [record[k] for k in ("layers","stripes","run","minimum_mib")] != [8,16,32,128] or
                not record["matrices"]):
            raise ValueError("Inconsistent code sample")
        seen.add(name)
        for row in sorted(record["matrices"], key=lambda r: -r["total_bytes"]):
            kind = row["kind"]
            a = estimate(kind, row["histogram"])
            n = len(row["sampled"])
            if not 0 < n == min(row["tensors"], 8) or len(set(row["sampled"]))!=n or (
                    a["weights"] > n*16*32*FORMATS[kind][1] or row["total_bytes"] < 128*2**20):
                raise ValueError("Invalid sample size")
            lines.append(f"| {name} | {row['role']} | {kind} | {row['total_bytes']/2**20:,.1f} | "
                         f"{a['weights']:,} | {a['entropy']:.3f} | {a['huffman']:.3f} | "
                         f"{a['ideal_saving']:.2%} | {a['huffman_saving']:.2%} |")
    if not seen:
        raise ValueError("Empty code sample")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", choices=("qwen4", "inkling2", "qwen38"), nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for name in args.models:
        result = sample(name, 128)
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")
        records.append(result)
    if args.report:
        args.report.write_text(report(records), encoding="utf-8", newline="\n")
