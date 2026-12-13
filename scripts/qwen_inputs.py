"""Rebuild the bundled test IDs using the checkpoint's own tokenizer."""
import argparse
from pathlib import Path

from tokenizers import Tokenizer


def chat(text):
    return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n")


def make(path, tokenizer):
    for name in ("prompts", "validation", "dev"):
        lines = (path / f"{name}.txt").read_text().splitlines()
        with (path / f"{name}.ids").open("w") as f:
            for line in lines:
                s = chat(line) if name in ("dev", "prompts") else line
                print(*tokenizer.encode(s).ids, file=f)
    with (path / "the.ids").open("w") as f:
        print(*tokenizer.encode("The").ids, file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", default="models/q05", type=Path)
    make(Path("tests/qwen"), Tokenizer.from_file(str(p.parse_args().folder / "tokenizer.json")))
