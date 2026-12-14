"""Prepare and verify exact CPU matrix layouts from a local Qwen4 GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time

import weight_cache

# One table directory per file. The extra pair means an arbitrary 16-bit
# offset * 4 plus one AVX2 register never runs past the mapped tables.
TAG = b"LMCPUD1\0"
HEADER = struct.Struct("<8sIII44x")
MATRIX = struct.Struct("<96sIIQ16x")
Q8, BF = 8, 30
KINDS = {"bf16": BF, "q8": Q8, "q8d": Q8}
PAIRED_TAG = b"LMCPUDP\0"


def format_tag(layout):
    return PAIRED_TAG if layout == "q8d" else TAG

# Store each 32-element group in the order consumed by the lane-local
# byte and word unpacks. Applying the inverse restores the GGUF order.
ORDER = tuple(4*i+j for i in (0, 2, 4, 6, 1, 3, 5, 7) for j in range(4))
MAX_TABLES = 8192


def encode(words):
    """Return 32-byte tables and fixed-size records or None if not representable."""
    import numpy as np
    if words.dtype != np.dtype("<u2") or words.ndim != 2 or not words.size or words.shape[1] % 64:
        raise ValueError("Expected complete rows of 16-bit words")
    rows, width = words.shape
    if rows % 2:
        raise ValueError("The kernel consumes pairs of rows")
    words = words.reshape(rows//2, 2, width//64, 64).transpose(0, 2, 1, 3)
    groups = np.ascontiguousarray(words.reshape(-1, 2, 32)[:, :, ORDER])
    hi = (groups >> 8).astype("u1")
    counts = np.bincount(hi.ravel(), minlength=256)
    common = np.argsort(-counts, kind="stable")[:16].astype("u1")
    lookup = np.full(256, 255, "u1")
    lookup[common] = np.arange(16)
    codes = lookup[hi]
    first = common.tobytes()
    tables = {first*2: 0}
    offsets = np.zeros(len(groups), "<u2")
    # Each 128-bit shuffle lane covers sixteen positions twice.
    # Most groups share table zero. Rare symbols replace only entries
    # absent from that particular lane, never the coefficients.
    for pos in np.flatnonzero(codes.max(axis=(1, 2)) > 15):
        lanes = []
        for start in (0, 16):
            abc = codes[pos, :, start:start+16]
            if abc.max() < 16:
                lanes.append(first)
                continue
            used = set(map(int, abc.flat)) - {255}
            values = hi[pos, :, start:start+16]
            add = sorted(set(map(int, values[abc == 255])))
            if len(used)+len(add) > 16:
                return None
            table = bytearray(first)
            slots = (i for i in range(15, -1, -1) if i not in used)
            for sym in add:
                j = next(slots)
                table[j] = sym
                abc[values == sym] = j
            lanes.append(bytes(table))
        k = tables.setdefault(b"".join(lanes), len(tables))
        if k >= MAX_TABLES:
            return None
        offsets[pos] = 8*k
    packed = np.empty((len(groups), 98), "u1")
    packed[:, :64] = groups.reshape(-1, 64)
    packed[:, 64:96] = codes[:, 0] | (codes[:, 1] << 4)
    packed[:, 96:] = offsets.view("u1").reshape(-1, 2)
    return b"".join(tables), packed.tobytes()


def decode(tables, data, shape):
    """Independent inverse using the stored offsets, selectors and low bytes."""
    import numpy as np
    rows, width = shape
    if (width <= 0 or width % 64 or rows < 1 or rows % 2 or
            not 32 <= len(tables) <= MAX_TABLES*32 or len(tables) % 32 or len(data) != rows*width//64*98):
        raise ValueError("Incorrect high-byte record count")
    pairs = np.frombuffer(tables, "u1").reshape(-1, 32)
    packed = np.frombuffer(data, "u1").reshape(-1, 98)
    offsets = packed[:, 96:].copy().view("<u2")
    if np.any(offsets % 8) or np.any(offsets >= 8*len(pairs)):
        raise ValueError("Invalid high-byte offset")
    idx = packed[:, 64:96]
    addresses = np.stack([idx & 15, idx >> 4], axis=1)
    addresses[:, :, 16:] += 16
    upper = pairs[offsets[:, :, None]//8, addresses]
    words = packed[:, :64].reshape(-1, 2, 32).astype("<u2") | (upper.astype("<u2") << 8)
    restored = np.empty_like(words)
    for j in range(32):
        p = (j & 3) | ((j & 4) << 2) | ((j & 24) >> 1)
        restored[:, :, j] = words[:, :, p]
    restored = restored.reshape(rows//2, width//64, 2, 64).transpose(0, 2, 1, 3)
    return restored.reshape(rows, width).tobytes()


def diagonal_pairs(groups, inverse=False):
    # Share a broadcast of eight bytes across two dot products. For a
    # source (stripe, row) with low bits (s, r), the destination low
    # bits are (s XOR r, s). The inverse maps (a, b) to (b, a XOR b).
    import numpy as np
    src = groups.reshape(-1,4,2,4,2,4)
    dst = np.empty(src.shape,dtype="u1")
    for s in range(2):
        for r in range(2):
            a,b = (s^r,s) if not inverse else (r,s^r)
            dst[:,:,a,:,b,:] = src[:,:,s,:,r,:]
    return dst.reshape(groups.shape)


def pack_eight(raw, rows, width, diagonal=False):
    """Rearrange Q8_0, retaining every signed coefficient and binary16 scale."""
    import numpy as np
    if (rows <= 0 or width <= 0 or rows % 8 or width % 64 or len(raw) != rows*width//32*34):
        raise ValueError("Q8_0 needs complete 8 by 64 tiles")
    original = np.frombuffer(raw, "u1").reshape(rows//8, 8, width//64, 2, 34)
    tiles = original.transpose(0, 2, 3, 1, 4).reshape(-1, 2, 8, 34)
    q = tiles[:, :, :, 2:] ^ 128
    q = q.reshape(-1, 2, 8, 8, 4).transpose(0, 1, 3, 2, 4)
    packed = np.empty((len(tiles), 544), dtype="u1")
    if diagonal:
        q = diagonal_pairs(q)
    packed[:, :512] = q.reshape(-1, 512)
    packed[:, 512:] = tiles[:, :, :, :2].reshape(-1, 32)
    return packed.tobytes()


def unpack_eight(raw, rows, width, diagonal=False):
    import numpy as np
    if (rows <= 0 or width <= 0 or rows % 8 or width % 64 or len(raw) != rows*width//32*34):
        raise ValueError("Invalid Q8_0 tile count")
    tiles = np.frombuffer(raw, "u1").reshape(rows//8, width//64, 544)
    original = np.empty((rows//8, 8, width//64, 2, 34), dtype="u1")
    original[:, :, :, :, :2] = tiles[:, :, 512:].reshape(rows//8, -1, 2, 8, 2).transpose(0, 3, 1, 2, 4)
    q = tiles[:, :, :512].reshape(rows//8, width//64, 2, 8, 8, 4)
    if diagonal:
        q = diagonal_pairs(q, inverse=True)
    original[:, :, :, :, 2:] = q.transpose(0, 4, 1, 2, 3, 5).reshape(
        rows//8, 8, width//64, 2, 32) ^ 128
    return original.tobytes()


def location(source, kind):
    return weight_cache.STORE / "dense" / kind / weight_cache.directory(source).name


def sizes(kind, rows, width):
    if rows < 4 or rows > 1048576 or width < 64 or width > 8192 or width % 64:
        raise ValueError("Invalid dense matrix shape")
    if kind == BF and rows % 4 == 0:
        return rows*width//64*98
    if kind == Q8 and rows % 8 == 0:
        return rows*width//32*34
    raise ValueError("Unsupported dense layout")


def read_record(file, record):
    buf = file.read(record.size)
    if len(buf) != record.size:
        raise ValueError("Truncated dense layout header")
    return record.unpack(buf)


def verify(source, layout, full=False, folder=None):
    root = folder or location(source, layout)
    path = root / "weights.bin"
    if not (root / "manifest.json").is_file():
        raise ValueError(f"Run scripts/prepare_dense.py qwen4 --layouts {layout} first.")
    info = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    kind = KINDS[layout]
    if info["sources"] != weight_cache.sources(source) or info["file"] != weight_cache.identity(path):
        raise ValueError("Dense layout or GGUF changed")
    if full and weight_cache.sha256(path) != info["sha256"]:
        raise ValueError("Dense layout checksum mismatch")
    with path.open("rb") as f:
        tag, ty, total, count = read_record(f, HEADER)
        if (tag != format_tag(layout) or ty != kind or not 1 <= total <= 1024 or total != len(info["matrices"]) or
                not 0 <= count <= MAX_TABLES or bool(count) != (kind == BF)):
            raise ValueError("Invalid dense layout header")
        if not full:
            return path
        tables = f.read(count*32)
        if kind == BF:
            f.seek((MAX_TABLES+1-count)*32, 1)
        files = weight_cache.shards(source)
        seen = set()
        for r in info["matrices"]:
            text, width, rows, length = read_record(f, MATRIX)
            name = text.rstrip(b"\0").decode("ascii")
            if (not name or name in seen or name != r["name"] or [width, rows] != r["shape"] or
                    length != sizes(kind, rows, width) or len(text.rstrip(b"\0")) >= 96 or
                    length > 1 << 30 or not 0 <= r["shard"] < len(files) or r["offset"] < 0):
                raise ValueError("Invalid dense matrix")
            seen.add(name)
            codes = f.read(length)
            restored = (decode(tables, codes, (rows, width)) if kind == BF
                        else unpack_eight(codes, rows, width, layout=="q8d"))
            with files[r["shard"]].open("rb") as src:
                src.seek(r["offset"])
                original = src.read(len(restored))
            if original != restored or hashlib.sha256(original).hexdigest() != r["sha256"]:
                raise ValueError(f"Cannot reproduce source tensor {name}")
        if f.tell() != os.fstat(f.fileno()).st_size:
            raise ValueError("Unexpected bytes after last matrix")
    return path


class TableLimit(ValueError):
    """Keep a tensor in the original GGUF when the file directory fills."""


def merge_tables(tables, codes, directory):
    import numpy as np
    if not codes or not tables or len(tables) % 32 or len(codes) % 98:
        raise ValueError("Incomplete high-byte tables or codes")
    local = [tables[i:i+32] for i in range(0, len(tables), 32)]
    if len(directory)+sum(t not in directory for t in local) > MAX_TABLES:
        raise TableLimit("Too many high-byte lookup tables")
    packed = np.frombuffer(codes, "u1").copy().reshape(-1, 98)
    ids = packed[:, 96:].view("<u2")
    if np.any(ids % 8) or np.any(ids >= 8*len(local)):
        raise ValueError("Invalid offset in local table")
    offsets = np.array([8*directory.setdefault(t, len(directory)) for t in local], "<u2")
    ids[:] = offsets[ids//8]
    return packed.tobytes()


def prepare(source, layout):
    import gguf
    import numpy as np
    start = time.perf_counter()
    kind = KINDS[layout]
    before = weight_cache.sources(source)
    folder = location(source, layout)
    folder.parent.mkdir(parents=True, exist_ok=True)
    matrices, skipped, directory = [], [], {}
    original_size = 0
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        path = stage / "weights.bin"
        with path.open("xb") as out:
            out.seek(HEADER.size + (32*(MAX_TABLES+1) if kind == BF else 0))
            for shard, fname in enumerate(weight_cache.shards(source)):
                meta = gguf.GGUFReader(fname)
                for tensor in meta.tensors:
                    name = tensor.name
                    if (int(tensor.tensor_type) != kind or len(tensor.shape) != 2 or
                            not (name.startswith("blk.") or name == "output.weight")):
                        continue
                    width, rows = map(int, tensor.shape)
                    if width % 64 or width > 8192 or rows % (4 if kind == BF else 8):
                        skipped.append(name)
                        continue
                    length = sizes(kind, rows, width)
                    if len(name.encode("ascii")) >= 96 or length > 1 << 30:
                        raise ValueError(f"Large dense matrix {name}")
                    raw = tensor.data.tobytes()
                    if kind == BF:
                        encoded = encode(np.frombuffer(raw, "<u2").reshape(rows, width))
                        if encoded is None:
                            skipped.append(name)
                            continue
                        try:
                            codes = merge_tables(*encoded, directory)
                        except TableLimit:
                            skipped.append(name)
                            continue
                    else:
                        codes = pack_eight(raw, rows, width, layout=="q8d")
                    if len(codes) != length:
                        raise ValueError("Unexpected encoded size")
                    out.write(MATRIX.pack(name.encode("ascii"), width, rows, length))
                    out.write(codes)
                    original_size += len(raw)
                    matrices.append(dict(name=name, shape=[width, rows], offset=int(tensor.data_offset),
                                         shard=shard, sha256=hashlib.sha256(raw).hexdigest()))
                print(f"{layout} shard {shard+1}, {len(matrices)} matrices, {len(directory)} table pairs", flush=True)
            out.seek(0)
            out.write(HEADER.pack(format_tag(layout), kind, len(matrices), len(directory)))
            out.write(b"".join(directory))
        info = dict(matrices=matrices, skipped=skipped, sources=before, original_bytes=original_size,
                    file=weight_cache.identity(path), sha256=weight_cache.sha256(path))
        (stage / "manifest.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        verify(source, layout, full=True, folder=stage)
        if folder.exists() or before != weight_cache.sources(source):
            raise ValueError("Source changed or destination exists")
        stage.rename(folder)
    print(f"{layout}, {len(matrices)} matrices reproduced in full, {original_size:,} -> "
          f"{info['file']['bytes']:,} bytes including metadata, {len(skipped)} skipped, "
          f"{time.perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    from local import resolve_model
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen4"])
    p.add_argument("--layouts", nargs="+", choices=list(KINDS), default=["bf16","q8"])
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    model = resolve_model(args.model)
    for layout in args.layouts:
        if args.verify or location(model, layout).exists():
            verify(model, layout, full=True)
            print(f"{layout} verified every scale and coefficient")
        else:
            prepare(model, layout)
