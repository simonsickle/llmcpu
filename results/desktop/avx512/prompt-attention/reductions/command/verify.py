"""Verify Linux installation, fallback and profile evidence from the article command."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/long/chat/live.py").is_file())
sys.path.insert(0, str(ROOT/"results/desktop/kv-wide/long/chat"))
import live

BASE = "4f3555ff9988346ee11cfda370c329fd2a7d3be08331f01be521f7b8f86da980"
PROGRAM = dict(preset=live.SERVER, reductions=live.SERVER, profile=live.SERVER+"-profile",
               restricted="build/desktop-avx2/bin/llama-server")
LOGS = ("normal", "restricted", "python", "abi", "slots", "windows", "limits", "dense")
KNOBS = {"LLMCPU_FA512_MAX":"1", "LLMCPU_FA512_SOFTMAX":"1"}


def ledger(path, count):
    records = (HERE/path).read_text().splitlines()
    pairs = {k:h for h,k in (s.split("  ", 1) for s in records)}
    live.need(len(pairs)==len(records)==count and
              all(re.fullmatch("[a-f0-9]{64}", h) for h in pairs.values()), path)
    return pairs


def sources(history):
    src = ledger("source.sha256", 352)
    live.need(live.digest(ROOT/live.DOCUMENT)==live.DOCUMENT_SHA, "Article")
    if history:
        export = subprocess.check_output(["git", "archive", BASE, "src", "scripts", "tests", "examples",
                                          "Makefile", "llmcpu.ps1"], cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(export)) as archive:
            tree = {f.name:sha256(archive.extractfile(f).read()).hexdigest() for f in archive if f.isfile()}
        live.need(src==tree, "Application source at the measured revision")
    return src


def launch(mode, raw, src, bins):
    item = json.loads(raw)
    live.need((json.dumps(item, indent=2, sort_keys=True)+"\n").encode()==raw, "Unexpected capture format")
    path = PROGRAM[mode]
    profiles = item["profile_graphs"]
    live.need(type(profiles) is int and profiles==(24 if mode=="profile" else 0), "Profile state")
    hits = []
    if mode=="restricted":
        status = ["Prompt attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
                  "one to four batch workers and at least 64 queries in a batch.",
                  "Paired attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
                  "one to four workers and more than 2,048 visible keys."]
    else:
        extra = mode!="preset"
        terms = ["", "K pack ", "mask "] + (["max ", "softmax "] if extra else [])
        hits = ["llmcpu tiled attention "+k+"AVX-512" for k in terms]+live.MARKERS
        status = ["Prompt attention used AVX-512, key transpose, uniform masks" +
                  (", maximum, softmax." if extra else "."),
                  "Paired attention used AVX-512, prefetch, extended range."]
    expected = dict(revision=BASE, mode=mode, program=path, binary=bins[path],
                    command=live.ARGS+["--tuned-ops"], extra={} if mode=="preset" else KNOBS,
                    model_sha256=live.MODEL_SHA, document_sha256=live.DOCUMENT_SHA,
                    launcher_sha256=src[live.ARGS[0]], answer="50%", stdout="50%\n", stop="stop",
                    prompt=5242, cached=0, generated=4, weights="mapped", profile_graphs=profiles,
                    batch=dict(mask="0x15", threads=3, strict=False, expert_rows=0, expert_strip=0,
                               matrix_rows=0, min_tokens=2),
                    attention=sorted(hits), status=["qwen3-0.6b "+line for line in status])
    item["attention"] = sorted(item["attention"])
    live.need(json.dumps(item, sort_keys=True)==json.dumps(expected, sort_keys=True),
              (mode, [k for k in expected if expected[k]!=item.get(k)]))


def checks(records):
    for key, wide in (("normal", 1), ("restricted", 0)):
        lines = records[key].splitlines()
        features = json.loads(lines[-1])
        live.need(features["AVX2"]==1 and features["VNNI_VL"]==features["VNNI_512"]==wide, key)
        live.need("Stock dispatch and single-column replay references passed." in lines, key)
        check = ("Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 match upstream bit for bit" if wide
                 else "Skipped VNNI kernels. AVX2 dispatch checks passed.")
        live.need(check in records[key], key)
    for name, term in [("python", "Ran 411 tests"), ("python", "OK (skipped=1)"),
                       ("python", "skipped 'Windows processor registry'"), ("abi", "Detected the deliberate XMM6 clobber"),
                       ("slots", "score ownership, policy"), ("windows", "window checks passed"),
                       ("dense", "252 synthetic dense prefix gate checks passed"),
                       ("limits", "9261 prompt cut tests passed")]:
        live.need(term in records[name], name)
    for count in (271,198,88,21):
        live.need(f"Entered {count} of 477 Win64 assembly wrappers" in records["abi"], count)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--history", action="store_true")
    cli.add_argument("--compare", type=Path, help="Original article output directory")
    a = cli.parse_args()
    src = sources(a.history)
    bins = ledger("binaries.sha256",10)
    live.need(len({bins[k] for k in PROGRAM.values()})==3, "Three distinct executables")
    records = {}
    for k in LOGS:
        data = gzip.decompress((HERE/"raw"/(k+".log.gz")).read_bytes())
        if a.compare:
            live.need(data==(a.compare.parent/(k+".log")).read_bytes(), k)
        records[k] = data.decode()
    checks(records)
    for mode in PROGRAM:
        raw = (HERE/"raw"/(mode+".json")).read_bytes()
        if a.compare:
            live.need(raw==(a.compare/(mode+".json")).read_bytes(), mode)
        launch(mode, raw, src, bins)
    if a.compare:
        live.need((HERE/"binaries.sha256").read_bytes()==(a.compare.parent/"binaries.sha256").read_bytes(), "Binaries")
        live.need(all(live.digest(ROOT/k)==v for k,v in bins.items()), "Build changed")
    print("PASS four article replies, three Linux server builds, profile and fallback")


if __name__=="__main__":
    main()
