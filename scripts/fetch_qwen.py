"""Fetch pinned Qwen2.5 Instruct weights and build the shared BF16 GGUF."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

TOKENIZER = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}
MODELS = {
    "q05": ("0.5", "7ae557604adf67be50417f59c2c2f167def9a775", {
        "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
        "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    }),
    "q15": ("1.5", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", {
        "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
        "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    }),
    "q30": ("3", "aa8e72537993ba99e69dfaafa59ed015b17504d1", {
        "config.json": "eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b",
        "model-00001-of-00002.safetensors": "67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2",
        "model-00002-of-00002.safetensors": "a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d",
    }),
}


# gguf-py from llama.cpp v1.1.1 with the bundled converter.
CONVERTED = {
    "q05": "4184651987ed98bca9d0f3de658ef14701a3a316338cffd44a2dd09d017e5ff3",
    "q15": "c7aaa9bf3ff3553a7371aea435b3c3d216df7b7e3e4fb17cb21706a3be617b8c",
    "q30": "bca77ba34d1437dd11d3d09716430ba9a9db4728de5bb8f2414df8a181d9be72",
}


def check(path, expected):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError(f"SHA256 mismatch for {path}, got {digest}, expected {expected}")
    print(f"verified {digest}  {path}", flush=True)


def fetch(key, download_only):
    size, revision, files = MODELS[key]
    folder = Path("models", key)
    folder.mkdir(parents=True, exist_ok=True)
    repo = f"https://huggingface.co/Qwen/Qwen2.5-{size}B-Instruct"
    path = folder / "bf16.gguf"
    ready = path.exists() and not download_only
    if ready:
        check(path, CONVERTED[key])
    for name, digest in (TOKENIZER | files).items():
        if ready and name.endswith(".safetensors"):
            continue
        target = folder / name
        if target.exists():
            check(target, digest)
            continue
        tmp = target.with_name(name + ".part")
        # Some mirrors only expose main. In either case verify the pinned bytes.
        for rev in (revision, "main"):
            url = f"{repo}/resolve/{rev}/{name}"
            rc = subprocess.call(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "30",
                                  "--output", tmp, url])
            if not rc:
                break
        if rc:
            raise RuntimeError(f"Unable to download {name}")
        check(tmp, digest)
        tmp.replace(target)
    if not download_only:
        if not ready:
            subprocess.run([sys.executable, Path(__file__).with_name("qwen_gguf.py"), folder], check=True)
            check(path, CONVERTED[key])
        else:
            print(f"Reusing {path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=MODELS)
    p.add_argument("--download-only", action="store_true")
    a = p.parse_args()
    for model in a.models:
        fetch(model, a.download_only)
