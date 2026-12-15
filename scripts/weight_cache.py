"""Manage immutable, model-specific, memory-mapped GGML repack files."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import fetch_desktop

STORE = Path(__file__).resolve().parents[1] / "models" / ".llmcpu"
# The layout ID records the original packer revision. b13171 uses the same
# ggml allocation and repacking sources. Bump it if those formats change.
FORMAT = "x86-ggml-261cd49-q4kx8-v1"
PREPARED = ("adaptive", "packed", "stream", "pipeline", "preload")
MODES = ("auto", "repack", *PREPARED, "mapped", "stream-gguf", "resident")


def shards(model):
    match = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", model.name, re.I)
    if not match:
        return [model]
    prefix, count = match.groups()
    return [model.with_name(f"{prefix}-{i:05}-of-{count}.gguf") for i in range(1, int(count)+1)]


def identity(path):
    s = path.stat()
    return dict(bytes=s.st_size, modified_ns=s.st_mtime_ns, file_id=s.st_ino, device=s.st_dev)


def sources(model):
    return {str(p.resolve()): identity(p) for p in shards(model)}


def directory(model):
    tag = json.dumps([FORMAT, sources(model)], sort_keys=True).encode()
    return STORE / hashlib.sha256(tag).hexdigest()


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(model, full=False, folder=None):
    """Fast launches check identity, size and timestamps. --verify hashes every byte."""
    folder = folder or directory(model)
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if info["format"] != FORMAT or info["sources"] != sources(model):
        raise ValueError("Prepared weights do not match the source GGUFs.")
    actual = {p.name: identity(p) for p in folder.glob("*.pack")}
    if not actual or info["packed"] != actual:
        raise ValueError(f"Changed or incomplete prepared weights at {folder}")
    if full:
        for name in [*info["sources"], *actual]:
            # Source entries are absolute. Packed entries are relative to the manifest.
            if sha256(folder / name) != info["sha256"][name]:
                raise ValueError(f"SHA-256 mismatch for {name}")
    return folder


def prepare(model, load):
    """Publish a cache only after every tensor has been filled and the server is closed."""
    dest = directory(model)
    if dest.exists():
        return check(model, full=True)
    files = sources(model)
    STORE.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(STORE).free < sum(p["bytes"] for p in files.values()):
        raise OSError("Insufficient space for a second copy of the model's repackable weights.")
    with tempfile.TemporaryDirectory(dir=STORE, prefix="preparing-") as stage:
        folder = Path(stage)
        evidence = load(folder)
        done = [int(line.split()[2]) for line in evidence if line.startswith("llmcpu packed ")]
        actual = {p.name: identity(p) for p in folder.glob("*.pack")}
        if not actual or sorted(done) != sorted(p["bytes"] for p in actual.values()):
            raise RuntimeError("The runtime did not finish preparing every packed weight file.")
        print(f"Hashing {sum(p['bytes'] for p in actual.values())/2**30:.2f} GiB of packed weights "
              "and the original GGUFs once...", flush=True)
        hashes = {name: sha256(folder / name) for name in [*files, *actual]}
        if sources(model) != files:
            raise ValueError("The source changed during weight preparation.")
        manifest = dict(format=FORMAT, sources=files, packed=actual, sha256=hashes)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        folder.rename(dest)
    return check(model)


def options(model, backend, mode, env, *, create=None, external=False, pack_dir=None):
    for name in ("LLMCPU_PACK_CREATE", "LLMCPU_PACK_DIR", "LLMCPU_PACK_SOURCE", "LLMCPU_DEMAND", "LLMCPU_PREFETCH"):
        env.pop(name, None)
    if mode not in MODES:
        raise ValueError(f"Unsupported weight mode {mode}")
    if mode == "auto":
        mode = "adaptive" if (backend == "cpu" and not external and directory(model).is_dir()) else "repack"
        # The small mixed Granite pack benefits from reading dense
        # attention weights first and the expert projections on demand.
        if (mode == "adaptive" and sys.platform == "linux" and
                model.name in fetch_desktop.PACKAGES["granite-moe"][2] and
                model.stat().st_size == fetch_desktop.SINGLE_FILE_BYTES["granite-moe"]):
            mode = "stream"
    if mode == "repack":
        return mode, []
    if mode == "resident":
        return mode, ["--load-mode", "none", "--lazy-mode", "off"]
    if external or backend != "cpu":
        raise ValueError("Demand-paged weights require the bundled CPU runtime and a compatible target model.")
    env["LLMCPU_DEMAND"] = "1"
    if mode in ("mapped", "stream-gguf"):
        if mode == "stream-gguf":
            env["LLMCPU_PREFETCH"] = "gguf"
        return mode, ["--load-mode", "mmap", "--no-repack", "--no-warmup"]
    hints = {"adaptive": "adaptive", "stream": "experts", "pipeline": "pipeline", "preload": "all"}
    if mode in hints:
        env["LLMCPU_PREFETCH"] = hints[mode]
    env["LLMCPU_PACK_SOURCE"] = str(model.resolve())
    if create:
        env["LLMCPU_PACK_CREATE"] = "1"
        env["LLMCPU_PACK_DIR"] = str(create)
    else:
        if pack_dir is None and not directory(model).is_dir():
            raise ValueError("Run scripts/prepare_weights.py for this GGUF first.")
        env["LLMCPU_PACK_DIR"] = str(check(model, folder=pack_dir))
    return mode, ["--load-mode", "mmap", "--no-warmup"]
