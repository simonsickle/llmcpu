"""Encode compatible Inkling Q8_0 or Q5_0 experts as lossless, paired lookup tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time

import weight_cache

TAG = b"LMCPUP1\0"
FIVE = b"LMCPU5P\0"
HEADER = struct.Struct("<8sIIIII36x")
TABLES = 8192
START = HEADER.size + (TABLES+1)*32
PATTERN = re.compile(r"blk\.(\d+)\.ffn_down_exps\.weight")


# A local dictionary maps (Q8/Q5 alphabet pair, FP16 scale) to one
# unsigned 16-bit offset. Separate scale and byte arrays retain
# aligned 32-byte loads. Both guards cover a damaged 16-bit offset.
JOINT8 = b"LMCPUJ8\0"
JOINT5 = b"LMCPUJ5\0"
JOINT_STRIDE = 36
JOINT_LIMIT = 8192
JOINT_GUARD = JOINT_LIMIT * JOINT_STRIDE


def joint_directory(counts, total):
    if (len(counts) < 2 or counts[0] or not 1 <= total <= len(counts)*JOINT_LIMIT or
            any(not 1 <= b-a <= JOINT_LIMIT for a, b in zip(counts, [*counts[1:], total]))):
        raise ValueError("Invalid expert dictionary boundaries")


def join_tables(original, path, shape, layer, five=False):
    """Derive 18-byte records and per-expert tables from a verified lossless palette."""
    import numpy as np
    width, rows, experts = shape
    record_type = np.dtype([("q", "u1", (16,)), ("d", "<u2"), ("offset", "<u2")])
    short = np.dtype([("q", "u1", (16,)), ("offset", "<u2")])
    with original.open("rb") as src, path.open("xb") as dst:
        blocks, used = read_header(src, shape, layer, five)
        tables = np.frombuffer(src.read((TABLES+1)*32), dtype=np.uint8).reshape(-1, 32)
        dst.seek(HEADER.size + 4*experts)
        offsets, pages, deltas, total = [], [], [], 0
        per_expert = blocks//experts
        codes = np.empty(per_expert, dtype=short)
        for _ in range(experts):
            records = np.frombuffer(src.read(per_expert*20), dtype=record_type, count=per_expert)
            if np.any(records["offset"] % 8) or records["offset"].max() >= used*8:
                raise ValueError("Invalid source palette offset")
            pairs = records["offset"].astype(np.uint32) << 16 | records["d"]
            keys, inv, counts = np.unique(pairs, return_inverse=True, return_counts=True)
            if len(keys) > JOINT_LIMIT:
                return False
            # Place popular keys close together to share cache lines.
            order = np.argsort(-counts, kind="stable")
            ranks = np.empty(len(keys), dtype="<u2")
            ranks[order] = np.arange(len(keys), dtype="<u2") * 8
            keys = keys[order]
            scales = (keys & 65535).astype("<u2").view("<f2")
            if not np.isfinite(scales).all():
                return False
            offsets.append(total)
            pages.append(tables[keys >> 19].tobytes())
            deltas.append(scales.astype("<f4").tobytes())
            total += len(keys)
            codes["q"] = records["q"]
            codes["offset"] = ranks[inv]
            dst.write(codes.tobytes())
        for page in pages:
            dst.write(page)
        dst.write(bytes(32*JOINT_LIMIT))
        for d in deltas:
            dst.write(d)
        dst.write(bytes(4*JOINT_LIMIT))
        dst.seek(0)
        dst.write(HEADER.pack(JOINT5 if five else JOINT8, width, rows, experts, layer, total))
        joint_directory(offsets, total)
        dst.write(struct.pack(f"<{experts}I", *offsets))
    return True


def location(source, five=False, joint=False):
    directory = "palettes-q5" if five else "palettes"
    if joint:
        directory += "-joint"
    return weight_cache.STORE / directory / weight_cache.directory(source).name


def read_header(file, shape, layer, five=False, joint=False):
    raw = file.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("Truncated palette header")
    tag, width, rows, experts, index, tables = HEADER.unpack(raw)
    expect = (JOINT5 if five else JOINT8) if joint else (FIVE if five else TAG)
    limit = experts*JOINT_LIMIT if joint else TABLES
    if (tag != expect or [width, rows, experts] != shape or layer != index or not 0 <= layer < 64 or
            width % 32 or not 32 <= width <= 8192 or rows % 4 or not 4 <= rows <= 1048576 or
            not 2 <= experts <= 1024 or not 1 <= tables <= limit):
        raise ValueError("Invalid palette layout")
    blocks = width//32*rows*experts
    length = START + blocks*20
    if joint:
        length = HEADER.size + 4*experts + blocks*18 + tables*JOINT_STRIDE + JOINT_GUARD
        offsets = file.read(4*experts)
        if len(offsets) != 4*experts:
            raise ValueError("Truncated directory")
        joint_directory(list(struct.unpack(f"<{experts}I", offsets)), tables)
        file.seek(HEADER.size)
    if blocks > 1 << 25 or os.fstat(file.fileno()).st_size != length:
        raise ValueError("Incorrect palette data size")
    return blocks, tables


def compare(source, offset, path, shape, layer, five=False, joint=False):
    """Independently decode every byte, including the original FP16 scales."""
    import numpy as np

    original = hashlib.sha256()
    with path.open("rb") as codes, source.open("rb") as src:
        left, used = read_header(codes, shape, layer, five, joint)
        record_size = 18 if joint else 20
        if joint:
            per_expert = left//shape[2]
            directory = np.frombuffer(codes.read(4*shape[2]), dtype="<u4")
            starts = np.append(directory, np.uint32(used))
            pos = codes.tell()
            codes.seek(record_size*left, 1)
            tables = np.frombuffer(codes.read(used*32), dtype="u1").reshape(used, 32)
            codes.seek(32*JOINT_LIMIT, 1)
            fp32 = np.frombuffer(codes.read(used*4), dtype="<f4").reshape(used, 1)
            scales = fp32.astype("<f2")
            if (not np.isfinite(fp32).all() or not np.array_equal(
                    scales.astype("<f4").view("<u4"), fp32.view("<u4"))):
                raise ValueError("Invalid joint table scale")
            scale_bytes = scales.view("u1")
            codes.seek(pos)
        else:
            tables = np.frombuffer(codes.read((TABLES+1)*32), dtype=np.uint8).reshape(-1, 32)
        done = 0
        src.seek(offset)
        while left:
            n = min(left, 65536)
            records = np.frombuffer(codes.read(n*record_size), dtype=np.uint8).reshape(n, record_size)
            size = 22 if five else 34
            raw = src.read(n*size)
            if len(raw) != n*size:
                raise ValueError("Truncated GGUF expert")
            original.update(raw)
            w = np.frombuffer(raw, dtype=np.uint8).reshape(n, size)
            offsets = records[:, -2:].copy().view("<u2")
            if joint:
                expert = (done + np.arange(n)) // per_expert
                ids = offsets//8 + starts[expert, None]
                if np.any(offsets % 8) or np.any(ids >= starts[expert+1, None]):
                    raise ValueError("Invalid joint lookup offset")
                recovered = scale_bytes[ids[:, 0]]
            else:
                if np.any(offsets % 8) or int(offsets.max()) >= used*8:
                    raise ValueError("Invalid lookup offset")
                ids = offsets//8
                recovered = records[:, 16:18]
            x = records[:, :16]
            a = tables[ids, x & 15]
            b = tables[ids, (x >> 4) + 16]
            if five:
                # Convert from unsigned offset 128 back to offset 16.
                # Re-encode the two original bit planes independently.
                a, b = a - 112, b - 112
                bits = np.concatenate((a >> 4, b >> 4), axis=1)
                match = (max(a.max(), b.max()) <= 31 and
                         np.array_equal(np.packbits(bits, axis=1, bitorder="little"), w[:, 2:6]) and
                         np.array_equal((a & 15) | (b << 4), w[:, 6:]))
            else:
                match = np.array_equal(a ^ 128, w[:, 2:18]) and np.array_equal(b ^ 128, w[:, 18:])
            if not match or not np.array_equal(recovered, w[:, :2]):
                raise ValueError(f"Palette does not reproduce original bytes in layer {layer}")
            left -= n
            done += n
    return original.hexdigest()


def verify(source, full=False, five=False, joint=False):
    folder = location(source, five, joint)
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        option = " --q5" if five else ""
        if joint:
            option += " --joint"
        raise ValueError(f"Run scripts/prepare_palette.py inkling2{option} first.")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["sources"] != weight_cache.sources(source) or not data["matrices"]:
        raise ValueError("Missing palette data or changed GGUF")
    mask = 0
    for item in data["matrices"]:
        layer, shape = item["layer"], item["shape"]
        if type(layer) is not int or not 0 <= layer < 64 or mask & (1 << layer):
            raise ValueError("Invalid or duplicate expert matrix")
        path = folder / f"{layer}.bin"
        with path.open("rb") as f:
            blocks, used = read_header(f, shape, layer, five, joint)
        if (item["file"] != weight_cache.identity(path) or blocks != item["blocks"] or
                used != item["tables"]):
            raise ValueError("Changed palette file")
        if full and (weight_cache.sha256(path) != item["sha256"] or
                     compare(source, item["offset"], path, shape, layer, five, joint) != item["original_sha256"]):
            raise ValueError("Palette checksum mismatch")
        mask |= 1 << layer
    return folder, mask


def prepare(source, program, five=False, joint=False):
    import gguf

    start = time.perf_counter()
    folder = location(source, five, joint)
    folder.parent.mkdir(parents=True, exist_ok=True)
    before = weight_cache.sources(source)
    if not program.is_file() or len(before) != 1:
        raise ValueError("Build pack-palette and use a single-file Inkling 2 Mini GGUF.")
    meta = gguf.GGUFReader(source)
    kind = gguf.GGMLQuantizationType.Q5_0 if five else gguf.GGMLQuantizationType.Q8_0
    size = 22 if five else 34
    matrices, skipped = [], []
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        for tensor in meta.tensors:
            match = PATTERN.fullmatch(tensor.name)
            if not match or tensor.tensor_type != kind:
                continue
            shape = list(map(int, tensor.shape))
            layer = int(match[1])
            if (len(shape) != 3 or not 0 <= layer < 64 or shape[0]%32 or
                    shape[0]//32*shape[1]*shape[2]*size != tensor.n_bytes):
                raise ValueError("Unexpected expert layout")
            # Fresh descriptors matter here. The encoder reads only this
            # region. No paths or GGUF data are written to a subprocess log.
            path = stage / f"{layer}.bin"
            base = location(source, five)/path.name if joint else path
            reuse = joint and base.is_file()
            if not reuse:
                if joint:
                    base = stage / "source.bin"
                with source.open("rb", buffering=0) as src, base.open("xb", buffering=0) as dst:
                    src.seek(int(tensor.data_offset))
                    extra = ["q5"] if five else []
                    run = subprocess.run([program, *map(str, shape), str(layer), *extra], stdin=src, stdout=dst,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if run.returncode == 3:
                    if base.stat().st_size:
                        raise ValueError("Unexpected partial palette")
                    base.unlink()
                    skipped.append(layer)
                    print(f"Layer {layer} keeps its original {kind.name} weights.", flush=True)
                    continue
                run.check_returncode()
            if joint:
                ok = join_tables(base, path, shape, layer, five)
                if not reuse:
                    base.unlink()
                if not ok:
                    path.unlink()
                    skipped.append(layer)
                    print(f"Layer {layer} keeps its original {kind.name} weights.", flush=True)
                    continue
            with path.open("rb") as f:
                blocks, used = read_header(f, shape, layer, five, joint)
            offset = int(tensor.data_offset)
            digest = compare(source, offset, path, shape, layer, five, joint)
            matrices.append(dict(layer=layer, shape=shape, blocks=blocks, tables=used, offset=offset,
                                 original_sha256=digest, sha256=weight_cache.sha256(path),
                                 file=weight_cache.identity(path)))
            print(f"Layer {layer} matched {size*blocks:,} bytes, {used:,} tables, "
                  f"{path.stat().st_size/2**20:.2f} MiB", flush=True)
        if not matrices or folder.exists() or before != weight_cache.sources(source):
            raise ValueError("No compatible weights, source changed, or destination exists.")
        info = dict(matrices=matrices, skipped=skipped, sources=before)
        (stage / "manifest.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        stage.rename(folder)
    original = sum(x["blocks"]*size for x in matrices)
    stored = sum(x["file"]["bytes"] for x in matrices)
    print(f"Exact palette data {original:,} to {stored:,} bytes, {1-stored/original:.2%} smaller, "
          f"{time.perf_counter()-start:.2f} s", flush=True)


if __name__ == "__main__":
    from local import resolve_model, runtime
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["inkling2"])
    p.add_argument("--verify", action="store_true")
    p.add_argument("--joint", action="store_true", help="Use one index for a scale and both lookup tables")
    p.add_argument("--q5", action="store_true", help="Prepare the separate Q5_0 expert lookup files")
    args = p.parse_args()
    source = resolve_model(args.model)
    if args.verify or location(source, args.q5, args.joint).exists():
        path, mask = verify(source, full=True, five=args.q5, joint=args.joint)
        print(f"Verified every scale and quantized weight in {mask.bit_count()} matrices.")
    else:
        binary = runtime("cpu", None, {})
        prepare(source, binary.with_name("pack-palette"+binary.suffix), args.q5, args.joint)
