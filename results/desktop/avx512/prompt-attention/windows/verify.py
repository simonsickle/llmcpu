"""Reconstruct the Windows prompt sources and check the cross-build and direct ABI receipts."""
from argparse import ArgumentParser
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/avx512/prompt-attention/mask/verify.py").is_file())
BASE = ROOT/"results/desktop/avx512/prompt-attention/mask"
spec = spec_from_file_location("mask_control", BASE/"verify.py")
prev = module_from_spec(spec)
spec.loader.exec_module(prev)
from check import need, digest, files, hashes, ledger, encode
from relink import sha

PATCH = "fabb6eca445540113b4a4c9fec4e4e2eedf34ebe040a7665a24af923f4e5ccc1"
SOURCE = "a551abfa0e4ac88884bb55ff1980aee77a7c7ba68204d013c87bef9808ccb432"
TEXT = "35817a18066213d8f5ab11dabc5b860337bf95611e1a3e76f2c64d03a0174a27"
OPS = ("scores","values","pack","classify")
CHANGED = {"src/desktop/"+k for k in ("CMakeLists.txt","fa512.inc","fa512_external.cpp",
                                     "fa512_external.h","fa512_math.inc")}
DOCS = ("README.md","verify.py","record.py","verify-consumer.py","build.json","after.sha256",
        "release.patch.gz","native.json.gz","probe/README.md","probe/objects.py","probe/run.sh",
        "probe/probe.cpp","probe/registers.S","probe/integration.py")


def sums():
    return ledger({k:sha(HERE/k) for k in DOCS})


def apply(before, patch):
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for k,body in before.items():
            (folder/k).parent.mkdir(exist_ok=True, parents=True)
            (folder/k).write_text(body)
        sp.run(["patch","-p1","-F0","--batch","--forward","-s"],input=patch,cwd=folder,check=True)
        return {str(p.relative_to(folder)):sha(p) for p in folder.rglob("*") if p.is_file()}


def object_check(data, sources):
    raw = data["direct"]
    obj = json.loads(raw["objects.json"])
    need(obj["text_sha256"] == TEXT and obj["bytes"] == 5039 and obj["text_relocations"] == 0 and
         obj["imports"] == [] and obj["metadata"] == ["_fltused"], "Freestanding object")
    need(obj["offsets"] == dict(zip(("llmcpu_fa512_"+op for op in OPS),(0,1872,3872,4784),strict=True)),
         "Entry offsets")
    receipts = hashes(raw["receipts.sha256"])
    for k in ("inputs.sha256","objects.json","run.log"):
        need(receipts[k] == digest(raw[k].encode()), "Probe log "+k)
    for k,field in [("probe","caller_sha256"),("external.obj","coff_sha256"),("external.o","elf_sha256")]:
        need(receipts[k] == obj[field], "Different "+k)
    inputs = hashes(raw["inputs.sha256"])
    need(len(inputs) == 8, "Probe file count")
    for path,h in inputs.items():
        if path.startswith("results/desktop/"):
            need(sha(ROOT/path) == h, "Earlier object reader")
        elif "/src/desktop/" in path:
            need(sources["src/desktop/"+Path(path).name] == h, "Probe implementation")
        else:
            need(sha(HERE/"probe"/Path(path).name) == h, "Probe input")
    need(raw["run.log"].splitlines() == [
        "PASS 512 Windows product cases, 532480 score and 1064960 value outputs",
        "PASS 262144 transposed FP16 values, four layouts, unchanged MXCSR",
        "PASS 8388608 lane checks and 5120 strided mask classifications",
        "PASS four Windows register checks, XMM6..15 low 128 bits and eight nonvolatile GPRs"
    ], "Probe conclusions")
    results = [json.loads(s) for s in data["logs"]["object-check"].splitlines() if s.startswith("{")]
    need(len(results) == 2 and results[0] == obj | {"reference_sha256":obj["coff_sha256"]},
         "CMake and direct object comparison")
    need(results[1]["bytes"] == 1945 and results[1]["coff_sha256"] == data["coff"]["kv512"],
         "Previous paired object")
    need(data["coff"]["fa512"] == obj["coff_sha256"], "CMake object")
    need(raw["run.log"] in data["logs"]["direct"] and
         data["logs"]["direct"].endswith("PASS Windows prompt object and Linux ABI comparison\n"), "Probe exit")
    return obj


def consumers(data):
    log = data["logs"]["consumer"]
    results = {}
    for mode, count in [("ON",0),("OFF",4)]:
        h = data["callers"][mode]
        line, = [s for s in log.splitlines() if s.startswith("PASS consumer "+h+" ")]
        other, = [s for s in log.splitlines() if s.startswith("PASS Windows x64 consumer "+h+" ")]
        numbers = re.search(r"instructions ([0-9]+) zero EVEX or vpdp,",line)
        need(numbers and numbers[1]+" instructions, zero EVEX and vpdp" in other, "Baseline caller")
        fa = re.findall(r"llmcpu_fa512_[a-z_]+",line)
        kv = re.findall(r"llmcpu_kv512_[a-z_]+",other)
        need(set(fa) == ({"llmcpu_fa512_"+n for n in OPS} if count else set()) and len(kv) == count,
             "External symbols")
        need("/dev/shm/prompt99/"+mode in data["logs"]["cross"], "Missing build")
        results[mode] = dict(sha256=h,instructions=int(numbers[1]),prompt=fa,paired=kv)
    need("PASS baseline 4 prompt references" in log, "Active baseline")
    for flag in ("-mavx512f","-mno-avx2","-mno-fma","-mno-f16c","-D__FAST_MATH__=1",
                 "-D_M_FP_FAST=1","-ULLMCPU_FA512_EXTERNAL","-DLLMCPU_TEST_AVX2_ONLY"):
        need(log.count("PASS "+flag+" 0 prompt references") == 1, "Compile guard "+flag)
    return results


def inspect(data, delta):
    info = prev.verify(True)
    pins, _ = prev.identity(BASE/"rows","rows98")
    need(digest(delta) == PATCH and info["sources_sha256"] == digest(ledger(pins)), "Parent")
    old = data["before"]
    need(set(old) == {prev.old.CMAKE,prev.old.KERNEL} and
         all(digest(s.encode()) == pins[k] for k,s in old.items()), "Parent inputs")
    change = apply(old,delta)
    need(set(change) == CHANGED and change == hashes((HERE/"after.sha256").read_text()), "Five-file patch")
    pins.update(change)
    stage = data["logs"]["stage"]
    need(digest(ledger(pins)) == SOURCE and all(k in stage for k in (PATCH,SOURCE,
         "Ran 385 tests","OK (skipped=4)","PASS Windows prompt candidate")), "Candidate export")
    return dict(sources=pins, patch=PATCH, direct=object_check(data,pins),
                callers=consumers(data), records=digest(encode(data)))


def verify():
    need(sums() == (HERE/"SHA256SUMS").read_bytes(), "Archive hashes")
    data = json.loads(gzip.decompress((HERE/"native.json.gz").read_bytes()))
    info = inspect(data,gzip.decompress((HERE/"release.patch.gz").read_bytes()))
    need(encode(info) == (HERE/"build.json").read_bytes(), "Build summary")
    return info


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path)
    args = cli.parse_args()
    info = verify()
    if args.source:
        need(files(args.source) == info["sources"], "Source changes")
    print("PASS two Windows build graphs, eight baseline exclusions and the four prompt functions")
