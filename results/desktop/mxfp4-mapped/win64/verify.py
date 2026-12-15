"""Offline audit of Win64 bridge coverage and the scope of the include error."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from abi import NAMES, PASS, fingerprint, require, valid_hash, validate_coff, validate_probe

HERE = Path(__file__).resolve().parent


def load(path):
    def unique(items):
        obj = dict(items)
        require(len(obj)==len(items), "Duplicate JSON keys")
        return obj
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def check_files(root,hashes):
    for name,sha in hashes.items():
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts, "Non-local path")
        require(valid_hash(sha) and fingerprint(root/path)==sha, "File fingerprint mismatch "+name)


def inventory():
    entries = {}
    for line in (HERE/"SHA256SUMS").read_text().splitlines():
        sha,name = line.split("  ",1)
        require(name not in entries, "Duplicate checksum")
        entries[name]=sha
    paths = {str(p.relative_to(HERE)) for p in HERE.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.name!="SHA256SUMS"}
    require(set(entries)==paths, "Different files in the bridge archive")
    check_files(HERE,entries)


def recorded(record):
    check_files(HERE,record["sources"])
    old = (HERE/"src/legacy/check.cpp").read_text()
    fixed = (HERE/"src/guard.cpp").read_text()
    quoted = '#include "mx_mapped.inc"'
    require(old.count(quoted)==1 and old.replace(quoted, "#include <mx_mapped.inc>")==fixed,
            "The guard changed beyond include selection")
    require(record["linux"]["base"]==record["linux"]["linux"] and
            set(record["linux"]["base"])=={".text",".rodata",".rela.text"}, "Changed Linux code")
    validate_coff(record["coff"])
    require(record["coff"]["sections"][".rdata"]==record["gcc_windows"][".rodata"],
            "Windows constant mismatch")
    for key,multi in (("standalone_linux",False),("integrated_linux",True),("v1",False),("v2",True)):
        row = record["call_sites"][key]
        require(valid_hash(row["binary_sha256"]), "Missing caller binary fingerprint")
        symbols = set()
        for at,op,name in row["locations"]:
            require(re.fullmatch("[0-9a-f]+",at) and op in ("lea","call"), "Bad disassembly record")
            symbols.add(name)
        require(symbols==set(NAMES if multi else NAMES[:1]), "Unexpected symbols in "+key)
    for case in ("v1","v2"):
        item=record["probes"][case]
        correct=case=="v2"
        require(item["accepted"] is correct and
                item["error"]==(None if correct else "ValueError: Windows wrapper parity"),
                "Incorrect rejection accounting")
        chosen="src/windows/mx_mapped.inc" if correct else "src/legacy/mx_mapped.inc"
        require(item["selected"]==chosen and item["include_sha256"]==record["sources"][chosen],
                "Unexpected compiler dependency")
        require(item["references"]==sorted({e[2] for e in record["call_sites"][case]["locations"]}),
                "Wrong compiled calls")
        logs=[(HERE/f"evidence/{case}-{k}.txt").read_text() for k in ("negative","positive")]
        validate_probe(case,*logs,item["references"])


def replay(saved,run):
    validate_coff(run["coff"])
    def comparable(r):
        return {k:v for k,v in r.items() if k!="file_sha256"}
    require(comparable(saved["coff"])==comparable(run["coff"]), "Different COFF content")
    require(run["linux"]["linux"]==run["linux"]["windows"] and
            set(run["linux"]["linux"])=={".text",".rodata",".rela.text"}, "Linux code changed")
    require(set(run["archives"])=={"libggml.a","libggml-base.a","libggml-cpu.a"}
            and all(map(valid_hash,run["archives"].values())), "GGML build identity")
    for case in ("v1","v2"):
        trial=run["probes"][case]
        for field in ("references","include_sha256"):
            require(trial[field]==saved["probes"][case][field],"Compiler selection changed")
        require(trial["linked_image_sha256"]==saved["coff"]["image_sha256"],"Linked code differs")
        for variant in ("gcc","coff"):
            case_run=trial[variant]
            require(case_run["accepted"] is (case=="v2") and case_run["clobber_exit"]==90 and
                    valid_hash(case_run["executable_sha256"]), "Clobber or coverage failure")
            validate_probe(case,case_run["negative"],case_run["positive"],trial["references"])


def studies(root,index):
    require(len(index["mapped"])==6, "Unexpected number of full-model trials")
    mapped=root/"mxfp4-mapped"
    graphs=mapped/"graphs"
    experts=root/"mxfp4-experts"
    for folder,key in ((graphs,"graphs"),(mapped/"raw","mapped"),(experts,"experts")):
        check_files(folder,index[key])
    require(index["graphs"]["check.cpp"]==fingerprint(HERE/"src/legacy/check.cpp"),
            "Incorrect historical guard")
    runner=(graphs/"run.sh").read_text()
    require("PRIVATE_KERNEL" not in runner and '"$d/check.cpp" "$' in runner and
            "libggml-cpu.a" in runner,"Original graph launcher no longer links its own implementation")
    patch=(graphs/"candidate.patch").read_text()
    require('+#include "mx_mapped.inc"' in patch and "+++ b/src/desktop/mx_mapped.inc" in patch and
            "PRIVATE_KERNEL" not in patch and all(n in patch for n in NAMES), "Wrong integrated patch")
    build=load(graphs/"build.json")
    require(index["binaries"]==build["binaries"] and index["base"]==build["base"] and
            index["tree"]==build["tree"] and index["llama_cpp"]==build["llama.cpp"] and
            index["pinned_sources"]==build["original"], "Build identity")
    require(build["candidate"]["src/desktop/mx_mapped_512.S"]==fingerprint(HERE/"src/linux/mx_mapped_512.S"),
            "Integrated Linux assembly mismatch")
    log=(graphs/"graph.log").read_text().splitlines()
    require(log.count(PASS)==1 and log.count("PASS active=1 graphs=20 FP32=2004480 mapped_vs_packed=1694106 inactive=16")==1,
            "Missing graph checks")
    manifest=load(mapped/"manifest.json")
    require(set(index["mapped"])==set(manifest["reports"]), "Changed trial inventory")
    cases=Counter()
    for name,digest in index["mapped"].items():
        doc=load(mapped/"raw"/name)
        cases[doc["case"]]+=1
        binaries=doc["meta"]["sha256"]
        require(manifest["reports"][name]["sha256"]==digest and
                binaries["checker"]==index["binaries"]["check-desktop-logits"] and
                binaries["server"]==index["binaries"]["llama-server"], "Different executable in "+name)
    require(cases==dict(step=1,full=1,time=2,history=2), "Full-model trial mix")
    for name in index["experts"]:
        source=(experts/name).read_text()
        require("PRIVATE_KERNEL" not in source and "mx_mapped.inc" not in source, "Unexpected header in "+name)
    for kind in ("bench","check"):
        require('#include "candidate.hpp"' in (experts/f"src/{kind}.cpp").read_text(),"Expert caller")
    require("oss47_mapped8" in (experts/"src/candidate.hpp").read_text(), "Independent expert entry")
    for file in (experts/"src/proof.sha256",experts/"src/dual/proof.sha256"):
        for line in file.read_text().splitlines():
            sha,name=line.split()
            if name not in ("bench","check"):
                require(fingerprint(file.parent/name)==sha, "Expert source proof mismatch")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--desktop",type=Path,help="Cross-check neighboring studies under results/desktop")
    p.add_argument("--base",type=Path,help="Check selected original source files before building")
    p.add_argument("--replay",type=Path,help="Require both the direct COFF and GCC bridge results")
    args=p.parse_args()
    inventory()
    record=load(HERE/"evidence/record.json")
    index=load(HERE/"evidence/impact.json")
    recorded(record)
    print("Historical v1 rejected at 1/3. Corrected v2 passed 3/3 and 309,760 FP32 values.")
    fresh=HERE/"evidence/replay.json"
    if fresh.exists() or args.replay:
        replay(record,load(args.replay or fresh))
        print("GCC and linked COFF replay coverage verified.")
    if args.desktop:
        studies(args.desktop,index)
        print("Verified independent expert sources, integrated graph build and six full-model records.")
    if args.base:
        check_files(args.base,index["pinned_sources"])
        print("Pinned source files verified.")

if __name__=="__main__":
    main()
