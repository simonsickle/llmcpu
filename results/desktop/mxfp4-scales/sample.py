"""Bounded, read-only sample of GPT-OSS 20B singleton MXFP4 row tiles."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from struct import Struct, pack

GGUF = Path("models/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf")
EXPECTED_SIZE = 12109566624
EXPECTED_SHA = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
LIMIT = 16 << 20
ROLES = ("gate", "up", "down")
ROW = 90 * 17
EXPERT = 2880 * ROW
BLOCKS = 360
U32, U64 = Struct("<I"), Struct("<Q")
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
NAME = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def directory(data, size):
    """Parse GGUF v3 fixed metadata, string arrays and tensor descriptors only."""
    at = 0

    def take(n):
        nonlocal at
        start = at
        at += n
        need(at <= len(data), "Truncated GGUF or metadata exceeds 16 MiB")
        return start

    def u32():
        return U32.unpack_from(data, take(4))[0]

    def u64():
        return U64.unpack_from(data, take(8))[0]

    def text():
        count = u64()
        need(count <= 65536, "Unexpected GGUF key length")
        start = take(count)
        return data[start:at].decode("utf-8")

    need(data[:4] == b"GGUF", "Not GGUF")
    at = 4
    need(u32() == 3, "Expected little-endian GGUF 3")
    nt, nk = u64(), u64()
    need(72 <= nt <= 4096 and nk <= 4096, "Unexpected directory size")
    align = 32
    keys = set()
    for _ in range(nk):
        key, kind = text(), u32()
        need(key not in keys, "Duplicate metadata key")
        keys.add(key)
        if key == "general.alignment":
            need(kind == 4, "Expected uint32 alignment")
            align = u32()
            need(16 <= align <= 4096 and not align & (align - 1), "Unsupported alignment")
            continue
        n = 1
        if kind == 9:
            kind, n = u32(), u64()
            need(n <= 1000000, "Oversized metadata array")
        if kind == 8:
            for _ in range(n):
                take(u64())
        else:
            need(kind in SCALAR, "Invalid or nested metadata value")
            take(n * SCALAR[kind])

    offsets, names = {}, set()
    targets = {}
    for _ in range(nt):
        name, nd = text(), u32()
        need(1 <= nd <= 4 and name not in names, "Invalid GGUF tensor")
        names.add(name)
        dims = tuple(u64() for _ in range(nd))
        dtype, offset = u32(), u64()
        need(offset not in offsets and offset % align == 0, "Unexpected tensor offset")
        offsets[offset] = name
        match = NAME.fullmatch(name)
        if match:
            key = int(match[1]), match[2]
            need(dtype == 39 and dims == (2880, 2880, 32) and key not in targets,
                 "Unexpected MXFP4 expert geometry")
            targets[key] = offset
        else:
            need(dtype != 39, "Unrecognized MXFP4 tensor")
    need(set(targets) == {(i, role) for i in range(24) for role in ROLES}, "Missing experts")
    start = (at + align - 1) // align * align
    order = sorted(offsets)
    need(start <= len(data) and order[0] == 0 and start + order[-1] < size, "Invalid data span")
    limits = dict(zip(order, order[1:] + [size - start], strict=True))
    need(all(x + 32 * EXPERT <= limits[x] for x in targets.values()), "Truncated experts")
    return start, {k: start + v for k, v in targets.items()}


def selections(seed, experts, tiles):
    # Choose identical experts across the three projections for a given layer.
    # Each sample matches the 64-row singleton queue and four separated streams.
    for layer in range(24):
        prefix = pack("<II", seed, layer)
        ids = sorted(range(32), key=lambda i: sha256(prefix + bytes([i])).digest())[:experts]
        for expert in sorted(ids):
            for j in range(tiles):
                h = sha256(prefix + bytes([expert, j])).digest()
                first, end = 720 * j // tiles, 720 * (j + 1) // tiles
                tile = first + int.from_bytes(h[:8], "little") % (end - first)
                base, inner = divmod(tile, 16)
                rows = tuple(base * 64 + inner + 16 * i for i in range(4))
                for role in ROLES:
                    yield layer, role, expert, rows


def report(hist, spans):
    """Count actual 4 x 90 tile misses rather than assuming independent scales."""
    count, n = sum(spans.values()), sum(hist.values())
    need(count and n == count * BLOCKS, "Incomplete tiles")
    bins = [hist[e] for e in range(256)]

    def window(base, width):
        high = base + width - 1
        misses = sum(c for (a, b), c in spans.items() if a < base or b > high)
        return dict(low=base, high=high, bad_scales=n - sum(bins[base:high + 1]),
                    bad_tiles=misses, fraction=round(misses / count, 8),
                    minimum_speedup_if_replay=round(count / (count - misses), 6) if misses < count else None)

    def best(width, aligned):
        choices = range(0, 257 - width, width if aligned else 1)
        return min((window(a, width) for a in choices), key=lambda w:
                   (w["bad_tiles"], w["bad_scales"], abs(w["high"] - 127), w["low"]))

    return dict(tiles=count, scales=n, min=min(hist), max=max(hist),
                histogram=dict(sorted(hist.items())),
                tile_ranges={f"{a}-{b}": v for (a, b), v in sorted(spans.items())},
                fixed=[window(a, w) for a, w in [(96, 32), (104, 32), (112, 32), (112, 16)]],
                best={f"{w}_{'aligned' if aligned else 'rotated'}": best(w, aligned)
                      for w in (16, 32) for aligned in (True, False)})


def sample(fd, size, seed, experts, tiles):
    data = os.pread(fd, LIMIT, 0)
    header, targets = directory(data, size)
    h = sha256()
    hist = {r: Counter() for r in (*ROLES, "all")}
    spans = {r: Counter() for r in hist}
    misses = Counter()
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    for layer, role, expert, rows in selections(seed, experts, tiles):
        codes = bytearray()
        for row in rows:
            pos = targets[layer, role] + expert * EXPERT + row * ROW
            chunk = os.pread(fd, ROW, pos)
            need(len(chunk) == ROW, "Truncated MXFP4 row")
            h.update(pack("<Q", pos))
            h.update(chunk)
            codes.extend(chunk[::17])
        span = min(codes), max(codes)
        for r in (role, "all"):
            hist[r].update(codes)
            spans[r][span] += 1
        if span[0] < 96 or span[1] > 127:
            misses[layer] += 1
    measurements = {r: report(hist[r], spans[r]) for r in hist}
    nt = measurements["all"]["tiles"]
    need(nt == 72 * experts * tiles, "Unexpected tile count")
    return dict(schema=1, model=GGUF.name, expected_sha256=EXPECTED_SHA, full_hash_verified=False,
                size=size, directory_bytes=header, directory_sha256=sha256(data[:header]).hexdigest(),
                sample_sha256=h.hexdigest(), seed=seed, experts_per_layer=experts,
                tiles_per_expert_projection=tiles, bytes_requested=LIMIT + nt * 4 * ROW,
                row_bytes=nt * 4 * ROW, misses_96_127_by_layer=dict(sorted(misses.items())),
                measurements=measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=GGUF)
    parser.add_argument("--seed", type=int, default=65)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--tiles", type=int, default=2)
    args = parser.parse_args()
    need(0 <= args.seed < 2**32 and 1 <= args.experts <= 32 and 1 <= args.tiles <= 32 and
         args.experts * args.tiles <= 32, "Require 1–32 experts × tiles, product at most 32")
    fd = os.open(args.file, os.O_RDONLY | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        need(stat.S_ISREG(info.st_mode) and info.st_size == EXPECTED_SIZE, "Unexpected model size")
        out = sample(fd, info.st_size, args.seed, args.experts, args.tiles)
        end = os.fstat(fd)
        need((end.st_size, end.st_mtime_ns, end.st_ctime_ns) ==
             (info.st_size, info.st_mtime_ns, info.st_ctime_ns), "Model changed during inspection")
    finally:
        os.close(fd)
    out["script_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
