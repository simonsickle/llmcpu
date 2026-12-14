"""Prepare a centered low-rank candidate search for a local Qwen MTP head."""
import argparse
import json
import os
from pathlib import Path
import struct
import tempfile
import time

import weight_cache


MAGIC = b"LMCPUR1\0"
HEADER = struct.Struct("<8sIIII40x")
RANKS = (64, 128, 256, 384, 512, 768, 1024)


def location(source, rank):
    if rank not in RANKS:
        raise ValueError(f"Unsupported draft rank {rank}. Choose one of {RANKS}.")
    return weight_cache.STORE / "draft-projections" / weight_cache.directory(source).name / f"r{rank}"


def size(rows, width, rank):
    return HEADER.size + 4*width*rank + rows*(rank+8)


def verify(source, rank, full=False):
    directory = location(source, rank)
    path = directory / "projection.bin"
    if not path.is_file():
        raise ValueError(f"Prepare a rank {rank} projection for {source.name} before using it.")
    info = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    with path.open("rb") as f:
        header = f.read(HEADER.size)
    if len(header) != HEADER.size:
        raise ValueError("Missing draft projection header.")
    tag, rows, width, dim, kind = HEADER.unpack(header)
    if (tag != MAGIC or rows < 256 or rows % 8 or dim != rank or kind not in (2, 14)
            or not 32 <= width <= 8192 or width % 32 or size(rows, width, rank) != path.stat().st_size
            or (rows, width, dim, kind) != tuple(info["shape"]) or info["file"] != weight_cache.identity(path)
            or info["sources"] != weight_cache.sources(source)):
        raise ValueError("Invalid projection or changed draft weights.")
    if full and (weight_cache.sha256(path) != info["sha256"] or
                 weight_cache.sha256(source) != info["source_sha256"]):
        raise ValueError("Projection or source checksum mismatch.")
    return path


def pack_rows(projected):
    """One signed byte per coefficient. Cancel the unsigned activation offset per row."""
    import numpy as np

    n, rank = projected.shape
    if n % 8 or rank % 32 or not np.isfinite(projected).all():
        raise ValueError("Expected finite projected weights in complete 8 by 32 blocks.")
    scale = np.max(np.abs(projected), axis=1).astype("<f4") / np.float32(127)
    scale[scale == 0] = 1
    values = np.rint(projected / scale[:, None]).clip(-127, 127).astype(np.int8)
    correction = (-128 * np.sum(values, axis=1, dtype=np.int32)).astype("<i4")
    packed = np.empty((n//8, 8*rank+64), dtype=np.uint8)
    packed[:, :8*rank] = values.reshape(n//8, 8, rank//32, 32).transpose(0, 2, 1, 3).reshape(n//8, -1)
    packed[:, -64:-32] = correction.view(np.uint8).reshape(n//8, 32)
    packed[:, -32:] = scale.view(np.uint8).reshape(n//8, 32)
    return packed


def principal_basis(weights, rank):
    """Largest right singular directions via a small, symmetric Gram matrix."""
    import numpy as np

    # A common shift of all scores preserves the argmax. Remove the
    # across-token mean so the approximation does not spend rank on it.
    weights -= weights.mean(axis=0, dtype=np.float64).astype(np.float32)
    gram = weights.T @ weights
    energy, basis = np.linalg.eigh(gram)
    energy = np.maximum(energy[::-1].astype(np.float64), 0)
    if not np.isfinite(energy).all() or energy.sum() == 0:
        raise ValueError("Degenerate or non-finite draft projection.")
    retained = np.cumsum(energy)/energy.sum()
    return np.ascontiguousarray(basis[:, ::-1][:, :rank].T, dtype="<f4"), retained


def prepare(source, ranks):
    # Only preparation needs these optional dependencies. Generation uses C++ and AVX-VNNI.
    import gguf
    import numpy as np

    t0 = time.perf_counter()
    identity = weight_cache.sources(source)
    reader = gguf.GGUFReader(source)
    head = next(t for t in reader.tensors if t.name == "output.weight")
    width, rows = map(int, head.shape)
    kind = int(head.tensor_type)
    if kind not in (2, 14) or rows % 8 or width % 32 or max(ranks) > width or width > 8192:
        raise ValueError("Unsupported MTP vocabulary tensor.")
    print(f"{source.name}, {rows} x {width} {head.tensor_type.name}, {rows*width*4 / 2**30:.2f} GiB temporary FP32",
          flush=True)
    weights = np.empty((rows, width), dtype=np.float32)
    for start in range(0, rows, 2048):
        weights[start:start+2048] = gguf.dequantize(head.data[start:start+2048], head.tensor_type)
    print(f"Dequantized in {time.perf_counter()-t0:.2f}s. Computing centered principal directions...", flush=True)
    basis, retained = principal_basis(weights, max(ranks))
    print(f"Basis ready at {time.perf_counter()-t0:.2f}s. Hashing the source...", flush=True)
    digest = weight_cache.sha256(source)
    if identity != weight_cache.sources(source):
        raise RuntimeError("The source changed during preparation.")
    for rank in ranks:
        folder = location(source, rank)
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp) / "ready"
            stage.mkdir()
            path = stage / "projection.bin"
            with path.open("xb") as f:
                f.write(HEADER.pack(MAGIC, rows, width, rank, kind))
                f.write(basis[:rank].tobytes())
                for start in range(0, rows, 4096):
                    f.write(pack_rows(weights[start:start+4096] @ basis[:rank].T).tobytes())
            if path.stat().st_size != size(rows, width, rank):
                raise RuntimeError("Invalid projection size.")
            record = dict(shape=[rows, width, rank, kind], file=weight_cache.identity(path),
                          sources=identity, sha256=weight_cache.sha256(path), source_sha256=digest,
                          retained=float(retained[rank-1]))
            (stage / "manifest.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
            if folder.exists() or identity != weight_cache.sources(source):
                raise RuntimeError("Output already exists or the source changed.")
            stage.rename(folder)
        print(f"Rank {rank}, {record['retained']:.2%} centered energy, "
              f"{record['file']['bytes']/2**20:.1f} MiB, at {time.perf_counter()-t0:.2f}s", flush=True)


def main():
    from local import draft_options, resolve_model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=["qwen4", "qwen38"])
    parser.add_argument("--rank", nargs="+", choices=RANKS, type=int, default=[256])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.threads <= 256:
        parser.error("Choose 1 to 256 BLAS threads.")
    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[env] = str(args.threads)
    for name in args.models:
        model = resolve_model(name)
        options = draft_options(model, "mtp", 2)
        source = Path(options[-1]) if "--spec-draft-model" in options else model
        needed = []
        for rank in dict.fromkeys(args.rank):
            if args.verify or location(source, rank).exists():
                verify(source, rank, full=True)
                print(f"Verified {name} rank {rank}", flush=True)
            else:
                needed.append(rank)
        if needed:
            prepare(source, needed)


if __name__ == "__main__":
    main()
