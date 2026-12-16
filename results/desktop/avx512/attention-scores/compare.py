"""Compare the archived Qwen3 scores across two CPU dispatch settings on one Linux host."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"results/desktop/kv-wide/four").exists())
BASE = ROOT/"results/desktop"
COVERAGE = {
    "4b": ("kv-wide/four/serve", "four95-mapped", 3, 4, 17),
    "products": ("avx512/prompt-attention/serve", "fa97-mapped", 2, 3, 4),
    "transpose": ("avx512/prompt-attention/pack/serve", "pack97-mapped", 2, 3, 4),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, path):
    data = path.read_bytes()
    sums = {k:h for h,k in (s.split("  ",1) for s in (folder/"SHA256SUMS").read_text().splitlines())}
    check(sha256(data).hexdigest() == sums[str(path.relative_to(folder))], "Report checksum")
    return json.loads(gzip.decompress(data))


def compare(name):
    path, stem, arms, count, steps = COVERAGE[name]
    folder = BASE/path
    sp.run([sys.executable,"-BS",folder/"collect.py","--require","avx2"],check=True)
    auto, avx2 = (read(folder,folder/"raw"/(stem+k+".json.gz")) for k in ("-check","-avx2-check"))
    check(auto["settings"]["avx2"] is False and avx2["settings"]["avx2"] is True, "CPU policies")
    check(auto["server_sha256"] == avx2["server_sha256"] and auto["bank"] == avx2["bank"], "Server and tokens")
    check(auto["launches"].keys() == avx2["launches"].keys() and len(auto["launches"]) == arms, "Launch set")
    check(len(auto["rows"]) == arms*count, "Request count")
    for a,b in zip(auto["rows"], avx2["rows"], strict=True):
        for k in ("case","input_sha256","tokens","text","finish","truncated"):
            check(a.get(k) == b.get(k), "Request mismatch "+k)
        for k in ("cache_n","prompt_n","predicted_n"):
            check(a["timings"][k] == b["timings"][k], "Work mismatch "+k)
    for arm in auto["launches"]:
        def lines(doc):
            trace = doc["launches"][arm]["events"]
            return [s for s in trace if s.startswith("llmcpu slots scores ")]
        scores = lines(auto)
        check(scores == lines(avx2) and len(scores) == count*steps, "Score mismatch "+arm)
        rows = [row for row in auto["rows"] if row["case"]["arm"] == arm]
        check(len(rows) == count, "Incomplete arm")
        for idx, row in enumerate(rows):
            check(len(row["tokens"]) == steps, "Response length")
            n = row["case"]["length"]
            for step in range(steps):
                prefix = f"llmcpu slots scores 0 {n-1+step} {int(step==0)} 151936 "
                check(re.fullmatch(prefix+r"[0-9a-f]{64}",scores[idx*steps+step]), "Score metadata")
    print(f"PASS {name}: {arms} paths, {count} requests, {count*steps} score vectors per path "
          f"({151936*count*steps:,} FP32 values per path)")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--study",choices=COVERAGE,action="append")
    opt = parser.parse_args()
    for key in opt.study or COVERAGE:
        compare(key)
