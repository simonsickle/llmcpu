"""Verify a Linux AVX2 dispatch transcript against its parent build receipt."""
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def verify(text, checker):
    lines = text.splitlines()
    if (len(lines) < 10 or
            not lines[0].startswith("qemu-x86_64 version ") or
            not re.fullmatch("[0-9a-f]{64}  qemu-x86_64", lines[1]) or
            lines[2] != checker + "  check-kquants"):
        raise ValueError("Different programs")
    controls = [line for line in lines if line.startswith("LLMCPU_")]
    if controls != ["LLMCPU_Q4_RAW_BATCH=0", "LLMCPU_Q4_RAW_BATCH=1"] or lines[3] != controls[0]:
        raise ValueError("Unexpected switches")
    split = lines.index(controls[1])
    marker = "llmcpu Q4_K raw rows AVX2"
    for i, run in enumerate((lines[4:split], lines[split+1:])):
        if (run.count(marker) != i or "llmcpu Q4_K raw GEMV AVX2" not in run or
                any("VNNI" in line or "AVX-512" in line for line in run)):
            raise ValueError("Unexpected CPU dispatch")
        if run[-2:] != ["Raw Q4_K dots, panels and 36 full GGML graphs match stock.",
                        "Q4_K matches compiled tiled FP32 outputs with padded rows, extreme sums and partial tiles."]:
            raise ValueError("Missing graph results")


if __name__ == "__main__":
    verify((HERE / "haswell.txt").read_text(), json.loads((HERE.parent / "build.json").read_bytes())["checker"])
    print("PASS Haswell under QEMU, original and grouped AVX2")
