"""Check exact attention-mask shortcuts and optional reductions in padded query work."""
from argparse import ArgumentParser
import gzip
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/avx512/prompt-attention/verify.py").exists())
PREVIOUS = ROOT/"results/desktop/avx512/prompt-attention"
sys.path.insert(0, str(PREVIOUS))
prior_spec = spec_from_file_location("product_history", PREVIOUS/"verify.py")
old = module_from_spec(prior_spec)
prior_spec.loader.exec_module(old)
from check import digest, need, hashes, files, encode, ledger
from relink import SERVER, OBJECT, CPU, GGML, sha

spec = spec_from_file_location("mask_guard", HERE/"guard.py")
guard = module_from_spec(spec)
spec.loader.exec_module(guard)

FOLDERS = {"normal":"linux", "restricted":"desktop-avx2"}
DELTAS = {"mask98":"a24f25b789c9c201f4489c9ac45de4e45d91e9cf69b93188809495239b6437c1",
          "rows98":"e9d54e32e7b9c30cead3efeadd1565099e53f71a5f73b7546a9a657c31909a52"}
DOCS = ["README.md","verify.py","record.py","guard.py","probe.cpp","mask.cpp","mask.sh"]


def identity(folder, trial):
    prior = old.verify(True)
    original = json.loads(gzip.decompress((PREVIOUS/"pack/native.json.gz").read_bytes()))
    cmake = original["cmake"].encode()
    pins = old.sources(PREVIOUS/"pack", cmake, True)
    need(digest(ledger(pins)) == prior["sources_sha256"], "Wrong control")
    patch = gzip.decompress((folder/"release.patch.gz").read_bytes())
    need(digest(patch) == DELTAS[trial], "Wrong combined delta")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root/old.CMAKE
        path.parent.mkdir(parents=True)
        path.write_bytes(cmake)
        sp.run(["patch","-p1","--batch","--forward","-F0","-s"], input=patch, cwd=root, check=True)
        changed = {str(p.relative_to(root)):sha(p) for p in root.rglob("*") if p.is_file()}
    need(set(changed) == {old.CMAKE,old.KERNEL} and
         hashes((folder/"after.sha256").read_text()) == changed, "Source inputs")
    if trial == "rows98":
        need(changed[old.KERNEL] == hashes((HERE/"after.sha256").read_text())[old.KERNEL], "Changed products")
    return pins | changed, original


def mask_probe(raw, pins, libraries):
    need(hashes(raw["receipts.sha256"]) == {k:digest(raw[k].encode()) for k in ("inputs.sha256","run.log")},
         "Mask receipts")
    links = {Path(k).name:h for k,h in hashes(raw["inputs.sha256"]).items()}
    for k in ("mask.cpp","mask.sh"):
        need(links[k] == sha(HERE/k), "Direct test")
    for k in (old.KERNEL,old.CMAKE):
        need(links[Path(k).name] == pins[k], "Direct inputs")
    for k in GGML:
        need(links[Path(k).name] == libraries[k], "Libraries")
    lines = raw["run.log"].splitlines()
    need(lines.count(guard.MASK) == 1 and [s for s in lines if s.startswith("PASS ")] == [
         "PASS 8388608 half encodings across lanes and backgrounds, unchanged MXCSR",
         "PASS 34304 guarded tiles at four strides and 1 to 64 rows",
         "PASS 1064960 FP32 additions at four rounding modes, both denormal settings"], "Direct mask test")


def inspect(folder, trial, data):
    current, baseline = identity(folder, trial)
    source_sha = digest(ledger(current))
    stage = data["stage"]
    need(source_sha in stage and DELTAS[trial] in stage and "Ran 385 tests" in stage and "OK (skipped=4)" in stage,
         "Staged source test")
    results = {}
    for mode in FOLDERS:
        wide = mode == "normal"
        record = data["links"][mode]
        control = baseline["links"][mode]
        for k in ("control","compile","link","restricted","pack","members"):
            need(record[k] == control[k], "Different parent or build options "+k)
        new = record["candidate"]
        need(set(new) == {SERVER,OBJECT,"desktop-ops.cpp",*GGML}, "Candidate files")
        need((record["evex_sites"] > 0) == wide and record["products"] == control["products"], "SIMD code")
        for name in GGML-{CPU}:
            need(new[name] == control["control"][name], "Changed unrelated library")
        doc = data["graphs"][mode]
        need(doc["wide"] == wide and doc["pack"] is True, "Wrong probe mode")
        guard.audit(doc, False)
        for arm, expected in [("previous",control["control"]), ("candidate",new)]:
            linked = {Path(k).name:h for k,h in doc["links"][arm]["files"].items()}
            need(all(linked[Path(k).name] == expected[k] for k in GGML), "Graph libraries")
        rows = doc["cases"]
        def hits(mark):
            return sum(row["candidate"]["trace"].count(mark) for row in rows)
        results[mode] = dict(server=new[SERVER],cpu=new[CPU],operator=new[OBJECT],pairs=len(rows),
                             elements=sum(r["test"]["values"] for r in rows),
                             products=hits(guard.GEMM),transpose=hits(guard.PACK),mask=hits(guard.MASK))
    mask_probe(data["direct"], current, data["links"]["normal"]["candidate"])
    if trial == "rows98":
        prior = json.loads(gzip.decompress((HERE/"native.json.gz").read_bytes()))
        for mode, report in data["graphs"].items():
            for a, b in zip(report["cases"], prior["graphs"][mode]["cases"], strict=True):
                need(a["test"] == b["test"] and all(a["candidate"][field] == b["candidate"][field]
                     for field in ("inputs", "outputs")), "Changed trajectory for "+a["test"]["name"])
    for mode, item in results.items():
        counts = (item["products"],item["transpose"],item["mask"])
        need(item["pairs"] == 63 and item["elements"] == 10971136, "Graph coverage")
        need(counts == ((25,21,9) if mode == "normal" else (0,0,0)), "Dispatch counts")
    return dict(sources_sha256=source_sha, binary=results["normal"]["server"], patch=DELTAS[trial],
                records=digest(encode(data)), builds=results)


def sums(folder):
    docs = DOCS if folder == HERE else ["README.md"]
    keys = [*docs,"release.patch.gz","after.sha256","build.json","native.json.gz"]
    return ledger({k:sha(folder/k) for k in keys})


def verify(rows=False):
    folder = HERE/"rows" if rows else HERE
    if rows:
        verify(False)
    need(sums(folder) == (folder/"SHA256SUMS").read_bytes(), "Archive checksums")
    raw = json.loads(gzip.decompress((folder/"native.json.gz").read_bytes()))
    result = inspect(folder, "rows98" if rows else "mask98", raw)
    need(encode(result) == (folder/"build.json").read_bytes(), "Build evidence")
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rows", action="store_true")
    cli.add_argument("--source", type=Path)
    args = cli.parse_args()
    report = verify(args.rows)
    if args.source:
        need(digest(ledger(files(args.source))) == report["sources_sha256"], "Source export")
    print("PASS graphs, direct mask tests, controls and server", report["binary"])
