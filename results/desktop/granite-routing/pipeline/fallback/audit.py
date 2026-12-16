"""Reconstruct the failed pilot and the diagnostic trace from independent controls."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "results/desktop/granite-routing/two/model").is_dir())
GRANITE = ROOT / "results/desktop/granite-routing"
NATIVE = GRANITE / "pipeline/native"
MANIFEST = "7e90eb6b84bfb2be99d550b45718a19c43d82b280a9918b863fa1a7c00e719e0"
BUILD = "520aba2a672a264f27cbae6f1d49f41a4d758ad7c07dcff80ec656faa35210ce"
PRIOR = {
    2: ("two/model/raw/rows257-scores-mapped.json", "f8eac748b65faf92faab10a67596e416797284069cd15e4a83d9a3f08d3afe2b"),
    4: ("four/model/raw/rows456-v2-scores-mapped.json", "2084732e8ea17b47e2316cc919b4c5444f529465964863380efe6f81c6e713ea"),
}
CASES = [("cold15x32", 15, 32), ("15x32", 15, 32), ("15x64", 15, 64),
         ("509x32", 509, 32), ("128x32", 128, 32)]
MARK = "llmcpu Granite mapped pipeline AVX-512 VNNI"
ROWS = [f"llmcpu Granite Q{n}_K rows AVX-512 VNNI" for n in (4, 6)]
PROBE = "build/pipe74-probe/"


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    need(sha(data) == expected, "Changed file " + str(path))
    return data


def inputs():
    index = json.loads(checked(HERE / "manifest.json", MANIFEST))
    files = {}
    for name, item in index.items():
        raw = gzip.decompress(checked(HERE / name, item["gzip_sha256"]))
        need(len(raw) == item["bytes"] and sha(raw) == item["sha256"], name)
        files[name.removesuffix(".gz")] = raw
    return files


def ledger(lines):
    return {name: h for h, name in (line.split("  ", 1) for line in lines)}


def native(files):
    # The original server preflight pinned the two pilot drivers before either
    # rejected launch. The diagnostic build changes only the dispatch object.
    meta = json.loads(checked(NATIVE / "build.json", BUILD))
    data = checked(NATIVE / "logs.json.gz", meta["logs"]["gzip_sha256"])
    logs = json.loads(gzip.decompress(data))
    pre = logs["pipepre.log"]
    need(sha(pre.encode()) == meta["logs"]["files"]["pipepre.log"], "Changed preflight log")
    refs = ledger(line for line in pre.splitlines() if re.match("^[a-f0-9]{64}  ", line))
    need(len(refs) == 26 and refs["server"] == meta["server"] and refs["checker"] == meta["checker"],
         "Wrong checked executables")
    for name in ("serve.py", "protocol.py"):
        need(sha(files["live72/" + name]) == refs[name], "Wrong pilot " + name)
    patch = gzip.decompress(checked(NATIVE / "release.patch.gz", meta["patch_gzip_sha256"]))
    need(sha(patch) == meta["release"], "Changed server integration")
    path = "src/desktop/granite_pipe.inc"
    piece = patch.split(("+++ b/" + path + "\n").encode(), 1)[1].split(b"diff --git ", 1)[0]
    additions = piece.splitlines(keepends=True)[1:]
    need(all(line.startswith(b"+") for line in additions), "Unexpected pipeline diff")
    body = b"".join(line[1:] for line in additions)
    need(sha(body) == refs[path] == meta["after"][path], "Wrong original pipeline")
    lines = body.decode().splitlines(keepends=True)
    need("overlaps(x) || overlaps(ids) || overlaps(gate) || overlaps(up) || overlaps(down)" in lines[80],
         "Changed overlap predicate")
    probe = files["probe/granite_pipe.inc"]
    probe_files = ledger(files["raw/binaries.sha256"].decode().splitlines())
    need(list(probe_files) == [PROBE + name for name in ("dispatch.o", "llama-server", "dispatch.cpp",
                                                          "granite_pipe.inc")], "Probe outputs")
    need(probe_files[PROBE + "dispatch.cpp"] == refs["src/desktop/dispatch.cpp"] and
         probe_files[PROBE + "granite_pipe.inc"] == sha(probe) and
         probe_files[PROBE + "llama-server"] != refs["server"], "Probe identity")
    # Replace each diagnostic print block with its original early return.
    found = []

    def strip(match):
        code = int(match["code"])
        found.append(code)
        info = "overlaps(x),overlaps(ids),overlaps(gate),overlaps(up),overlaps(down)" if code == 81 else "0,0,0,0,0"
        need(match["info"] == info, "Probe bit layout")
        return "return false;"

    plain = re.sub(
        r'\{\n        if \(params && params->ith==0 && [^\n]+"blk\.23\."\)\) \{\n'
        r'            std::fprintf\(stderr,"llmcpu probe guard %d %s %d%d%d%d%d\\n",'
        r'(?P<code>\d+),graph->nodes\[first\]->src\[0\]->name,(?P<info>[^\n]+)\);\n'
        r'        \}\n        return false;\n    \}', strip, probe.decode())
    need(found == [28, 30, 36, 43, 56, 62, 74, 81, 91] and plain.encode() == body, "Probe delta")
    cc, *warnings, link, a, b, c, d = files["raw/link.log"].decode().splitlines()
    ok = [a, b, c, d]
    need(all("error:" not in line for line in warnings), "Unexpected compile failure")
    need(PROBE + "dispatch.cpp" in cc and PROBE + "dispatch.o" in cc and
         link.index(PROBE + "dispatch.o") < link.index("libggml-cpu.a") and
         PROBE + "llama-server" in link, "Probe compile or link")
    need(ok == [name + ": OK" for name in probe_files], "Probe hash checks")
    return ok


def layer(n, k):
    bits = 6 if k in (0, 1, 2, 5, 8, 11, 14, 17, 20, 21, 22, 23) else 4
    return f"{MARK} {n} q{bits}_K blk.{k}.ffn_down_exps.weight"


def expected(n):
    name, pin = PRIOR[n]
    reference = json.loads(checked(GRANITE / name, pin))
    prior, = [r for r in reference["trials"] if r["arm"] == "prior"]
    need(reference["identity"]["settings"]["threads"] == n, "Wrong worker control")
    rows, rejected, reasons = [], [], []
    for req, (case, p, count) in zip(prior["requests"], CASES, strict=True):
        need((req["case"], req["prompt_n"], req["predicted_n"], req["cache_n"]) == (case, p, count, 0),
             "Wrong request " + case)
        for j, (token, score) in enumerate(zip(req["stream_ids"], prior["scores"][case], strict=True)):
            view = f"llmcpu slots view 0 {p if j == 0 else 1} 0 {0 if j == 0 else p+j-1} {int(j == 0)} 1 {p if j == 0 else 0}"
            logits = f"llmcpu slots scores 0 {p+j-1} {int(j == 0)} 49155 {score}"
            delivered = f"llmcpu delivered {token}"
            markers = [layer(n, k) for k in range(23)] if j else ([] if rows else ROWS)
            rows.append([view, markers, logits, delivered])
            rejected.extend((view, *([layer(n, k) for k in range(23)] if j else []),
                             layer(n, 23), logits, delivered))
            # The 509-ID prefill also has a full input microbatch with no output.
            if p == 509 and j == 0:
                reasons.extend(guard(56, "00000"))
            reasons.extend(guard(81, "10000"))
    return rows, rejected, reasons


def guard(code, bits):
    return [f"llmcpu probe guard {code} blk.23.ffn_gate_exps.weight {bits}",
            "llmcpu probe guard 36 blk.23.ffn_up_exps.weight 00000",
            "llmcpu probe guard 36 blk.23.ffn_down_exps.weight 00000"]


def replay(n, rows, reasons):
    reference, rejected, guard_log = expected(n)
    need(len(rows) == 192 and rows == reference, "Unexpected slot, fusion, score or token")
    need(len(reasons) == 579 and reasons == guard_log, "Unexpected last-layer guard or overlap flags")
    actual = [line for view, markers, score, token in rows for line in (view, *markers, score, token)]
    need(len(actual) == 4879 and len(rejected) == 5069, "Trace length")
    receipt = dict(lines=len(actual), sha256=sha(("\n".join(actual) + "\n").encode()),
                   granite=sum(x.startswith("llmcpu Granite ") for x in actual),
                   q4=sum(" q4_K" in x for x in actual), q6=sum(" q6_K" in x for x in actual))
    mismatch = (f"Trace divergence at 1, observed {len(actual)}, expected {len(rejected)}. "
                f"Actual {actual[:3]}, expected {rejected[:3]}")
    return receipt, mismatch


def verify(files):
    ok = native(files)
    report = []
    for n in (2, 4):
        raw = files[f"raw/observed-{n}.trace.json"]
        reasons = json.loads(files[f"raw/reasons-{n}.json"])
        receipt, mismatch = replay(n, json.loads(raw), reasons)
        failed = files[f"raw/pipe73-{n}-proof.log"].decode().splitlines()
        need(failed[0:4] == [f"fixed {arm} 22414680 Granite markers {count}"
                            for arm, count in (("upstream", 0), ("default", 0), ("rows", 2), ("pipe", 24))]
             and failed[6] == "Traceback (most recent call last):" and
             failed[-1] == "ValueError: " + mismatch, "Wrong pilot rejection")
        observer = files[f"raw/explain{n}.log"].decode().splitlines()
        need(observer[2:8] == failed[:6] and observer[8] == "192 positions " + sha(raw) and
             observer[-1] == "Diagnostic only, original failure: " + mismatch, "Observer log")
        report.extend([*ok, "Observed reference " + str(receipt), *map(str, Counter(reasons).items()),
                       "Diagnostic complete, matched original candidate trace"])
        print(f"{n} workers, {receipt['lines']} events, {receipt['q4']} Q4_K and {receipt['q6']} Q6_K fusions, "
              f"{len(reasons)//3-1} overlapping final outputs, {192*49155:,} FP32 scores by digest")
    need(files["raw/reasons.log"].decode().splitlines() == report, "Diagnostic replay console")


def extract(files, work):
    work.mkdir()
    for key, data in files.items():
        folder, name = key.split("/")
        if folder == "live72":
            path = work / "local-runs/fused65/live72" / name
        elif folder == "probe" and name.endswith((".py", ".sh")):
            path = work / "local-runs/slot74" / name
        else:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="Copy the original drivers into a new directory")
    parser.add_argument("--fresh", type=Path, help="Also check new probe outputs from reproduce.sh")
    args = parser.parse_args()
    bundle = inputs()
    verify(bundle)
    if args.extract:
        extract(bundle, args.extract)
    if args.fresh:
        d = args.fresh / "local-runs/slot74"
        for n in (2, 4):
            rows = json.loads(gzip.decompress((d / f"observed-{n}.trace.json.gz").read_bytes()))
            reasons = json.loads((d / f"reasons-{n}.json").read_bytes())
            receipt, divergence = replay(n, rows, reasons)
            need(divergence in (d / f"explain{n}.log").read_text(), "Missing fresh trace rejection")
            need("Observed reference " + str(receipt) in (d / f"reasons{n}.log").read_text(),
                 "Missing fresh diagnostic receipt")
            print("Fresh trace and fallback decisions matched for", n, "workers")
