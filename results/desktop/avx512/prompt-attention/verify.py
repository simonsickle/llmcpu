"""Reconstruct a prompt operator from the previous sources and verify both full graph comparisons."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/four/check.py").is_file())
FOUR = ROOT/"results/desktop/kv-wide/four"
sys.path.insert(0, str(FOUR))
import check as native
from check import digest, hashes, encode, ledger, files, need
sys.path.insert(0, str(FOUR/"rebuild"))
import audit as rebuild
import guard
from relink import CPU, GGML, OBJECT, SERVER

CMAKE = "src/desktop/CMakeLists.txt"
KERNEL = "src/desktop/fa512.inc"
PATCHES = ("922ee5febe2cb867dae7e0c1d8e4c90da989ca58ee2c871578b5c191b2ab7472",
           "2e3aecf00261eab557ee00ecf311ac420ba572a2c304b4e26b3d2118d594a312")


def sources(folder, original, packed):
    paths = json.loads((FOUR.parent/"long/build.json").read_bytes())["sources"]
    for p in (native.BASE, FOUR):
        paths.update(hashes((p/"after.sha256").read_text()))
    need(digest(ledger(paths)) == native.verify()["sources_sha256"], "Parent source list")
    need(digest(original) == paths[CMAKE] and KERNEL not in paths, "Original CMake input")
    patch = gzip.decompress((folder/"release.patch.gz").read_bytes())
    need(digest(patch) == PATCHES[packed], "Candidate patch")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/CMAKE).parent.mkdir(parents=True)
        (root/CMAKE).write_bytes(original)
        subprocess.run(["patch","--batch","--forward","-p1","-F0","-s"],check=True,input=patch,cwd=root)
        changed = {str(f.relative_to(root)):digest(f.read_bytes()) for f in root.rglob("*") if f.is_file()}
    need(set(changed) == {CMAKE, KERNEL} and changed == hashes((folder/"after.sha256").read_text()),
         "Changed source files")
    return paths | changed


def direct(raw, kernel, control):
    need(hashes(raw["receipts.sha256"]) == {k:digest(raw[k].encode()) for k in ("inputs.sha256","run.log")},
         "Transpose receipts")
    checks = {Path(k).name:h for k, h in hashes(raw["inputs.sha256"]).items()}
    need(checks["fa512.inc"] == kernel, "Transpose implementation")
    for name in ("pack.sh", "pack.cpp"):
        need(checks[name] == digest((HERE/"pack"/name).read_bytes()), "Transpose probe")
    for name in GGML:
        need(checks[Path(name).name] == control[name], "Transpose libraries")
    lines = raw["run.log"].splitlines()
    need(lines.count(guard.PACK) == 1, "Transpose dispatch")
    need([s for s in lines if s.startswith("PASS ")] ==
         [f"PASS {i} byte stride, 65536 patterns, unchanged guards and MXCSR" for i in (256,274,2048,2058)],
         "Half conversion")
    return 4*65536


def verify_arm(mode, link, graph, parent, packed):
    wide = mode == "normal"
    old, new = link["control"], link["candidate"]
    need(all(parent["outputs"][k] == old[k] for k in (*GGML, SERVER)), "Rebuilt control")
    need(set(new) == {*GGML, OBJECT, SERVER, "desktop-ops.cpp"}, "New files")
    need(all(new[k] == old[k] for k in GGML-{CPU}), "Unaffected libraries")
    need(set(old) == {k for k in link["link"] if not k.startswith("-")} | {SERVER, OBJECT} and
         all(link["link"].count(k) == 1 for k in GGML), "Link inputs")
    need(link["pack"] is packed and link["restricted"] is not wide and
         ("LLMCPU_TEST_AVX2_ONLY" in link["compile"]) != wide, "Compilation mode")
    need(all(re.fullmatch("[0-9a-f]{64}", v) for v in [*old.values(), *new.values()]), "Digests")
    need((link["evex_sites"] > 0) == wide and
         link["products"] == ({key:{"zmm_fma_sites":52} for key in ("128, 64", "64, 128")} if wide else {}),
         "Compiled operator")
    need(graph["wide"] is wide and graph["pack"] is packed, "Test variant")
    guard.audit(graph, False)
    for arm, expected in [("candidate",new), ("previous",old)]:
        libs = {Path(k).name:h for k,h in graph["links"][arm]["files"].items()}
        need(all(libs[Path(k).name] == expected[k] for k in GGML), "Graph libraries "+arm)
    rows = graph["cases"]
    return dict(server=new[SERVER], cpu=new[CPU], evex_sites=link["evex_sites"], cases=len(rows),
                elements=sum(r["test"]["values"] for r in rows),
                gemm=sum(guard.GEMM in r["candidate"]["trace"] for r in rows),
                pack=sum(guard.PACK in r["candidate"]["trace"] for r in rows))


def inspect(folder, raw, packed):
    previous = json.loads((FOUR/"rebuild/build.json").read_bytes())
    need(rebuild.sums() == (FOUR/"rebuild/SHA256SUMS").read_bytes() and
         previous == rebuild.verify(json.loads(gzip.decompress((FOUR/"rebuild/builds.json.gz").read_bytes()))),
         "Previous build")
    pins = sources(folder, raw["cmake"].encode(), packed)
    need("Ran 385 tests" in raw["stage"] and "OK (skipped=4)" in raw["stage"] and
         PATCHES[packed] in raw["stage"] and digest(ledger(pins)) in raw["stage"], "Stage results")
    results = {mode:verify_arm(mode, raw["links"][mode], raw["graphs"][mode], previous["builds"][mode], packed)
               for mode in ("normal","restricted")}
    n = direct(raw["direct"], pins[KERNEL], raw["links"]["normal"]["candidate"]) if packed else 0
    return dict(binary=results["normal"]["server"], builds=results, transposed_elements=n,
                sources_sha256=digest(ledger(pins)), patch=PATCHES[packed], records=digest(encode(raw)))


def sums(folder, packed):
    names = ["README.md", "verify.py", "after.sha256", "release.patch.gz", "native.json.gz", "build.json"]
    names += ["pack.cpp","pack.sh"] if packed else ["probe.cpp","guard.py","relink.py","record.py"]
    return ledger({k:digest((folder/k).read_bytes()) for k in names})


def verify(packed=False):
    folder = HERE/"pack" if packed else HERE
    if packed:
        verify(False)
    need(sums(folder, packed) == (folder/"SHA256SUMS").read_bytes(), "Checksums")
    raw = json.loads(gzip.decompress((folder/"native.json.gz").read_bytes()))
    report = inspect(folder, raw, packed)
    need(encode(report) == (folder/"build.json").read_bytes(), "Output identities")
    return report


def main(packed=False):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    report = verify(packed)
    if args.source:
        need(digest(ledger(files(args.source))) == report["sources_sha256"], "Changed source snapshot")
    print("PASS prompt operator", report["binary"])


if __name__ == "__main__":
    main()
