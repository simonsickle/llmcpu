"""Check the frozen build, wrapped assembly counts, synthetic runs and model records."""
from pathlib import Path
from collections import Counter
import argparse
import json
import re

import audit
import flow
import journal
from audit import digest, require

HERE = Path(__file__).resolve().parent
BUILD = "606fd394eaf2c19a456a941ced16db1a33fff5ff6b02e855ae1203b770cf2c74"
JOBS = ("flow","step","full","time","history")
NAMES = {job:"mxpanel51-"+job+".json" for job in JOBS}
PREFIX = "llmcpu MXFP4 "
OPTIONAL = "llmcpu VNNI encoding AVX-512VL"
VNNI = PREFIX+"AVX-VNNI"
RAW = PREFIX+"rows AVX-512 VNNI"
STRIP = "llmcpu requested MXFP4 strip 64 rows"
CASES = (
    ("Panel enabled",None,[VNNI,*audit.PANELS,RAW]),
    ("Option absent",180,[VNNI,RAW]),
    ("Panel disabled",180,[VNNI,RAW]),
    ("Stock",0,[PREFIX+"stock"]),
    ("AVX-512 disabled",0,[]),
    ("256-bit restriction",0,[]),
    ("MXFP4 disabled",0,[]),
    ("Pairing disabled",0,[VNNI]),
    ("Explicit 64-row queue",180,[VNNI,STRIP,RAW]),
)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+"\n").encode()


def sha(path):
    return digest(path.read_bytes())


def files(folder,hashes):
    for name,expected in hashes.items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts,"Path outside study")
        require(audit.sha(expected) and sha(folder/name)==expected,"Different "+name)


def build(base=None,candidate=None):
    p=HERE/"build.json"
    require(sha(p)==BUILD,"Changed build record")
    meta=audit.load(p)
    files(HERE,meta["captures"])
    patch=(HERE/"candidate.patch").read_bytes()
    original=re.sub(b"(?m)^$(?=\\n)",b" ",patch)
    require(digest(patch)==meta["patch_sha256"] and digest(original)==meta["raw_patch_sha256"],
            "Different patch")
    require(sha(HERE/"native.txt")==meta["native_sha256"],"Changed native transcript")
    if base:
        files(base,meta["original"])
        require(not (base/"src/desktop/mx_panel.h").exists(),"Panel already present")
    if candidate:
        files(candidate,meta["candidate"])
    return meta


def native(text):
    """Classify all nine fresh processes without relying on stdout buffering."""
    groups=[]
    rows=[]
    markers=[]
    for line in text.splitlines():
        if line.startswith("llmcpu "):
            markers.append(line)
        elif line.startswith("workers="):
            rows.append(line)
        else:
            require(line.startswith("PASS ") and len(groups)<len(CASES),"Unexpected graph output "+line)
            name,count,want=CASES[len(groups)]
            active=count is None
            encoding=markers.count(OPTIONAL)
            require(encoding<=int(VNNI in want),"Unexpected duplicate VNNI encoding")
            require(Counter(s for s in markers if s!=OPTIONAL)==Counter(want),"Kernel selection in "+name)
            expected=[f"workers={n} slots={s} prepares={4*n if active else count} tickets={180 if active else 0}"
                      for n in (1,3) for s in (1,4)]
            require(rows==expected,"Preparation or ticket count in "+name)
            # Two worker counts, two input layouts, two passes over eight
            # singleton cases plus one three-token case. Controls use only
            # the singleton F32 and signed-byte cases, once each.
            graphs = 2*2*(2*9 if active else 2)
            positions = 2*2*(2*(8+3) if active else 2)
            values = positions*4*2880
            tickets = (13+16)*2*2*45 if active else 0
            expected=(f"PASS enabled={int(active)} graphs={graphs} FP32={values} "
                      f"prepared_tickets={tickets} mixed={4 if active else 0}")
            require(line==expected,"Missing or incorrect coverage in "+name)
            groups.append(dict(name=name,graphs=graphs,values=values,tickets=tickets))
            rows=[]
            markers=[]
    require(len(groups)==len(CASES) and not rows and not markers,"Incomplete process list")
    return groups


def check_flow(doc,meta):
    require(doc["binary"]==meta["binaries"]["flow"] and doc["rounds"]==8 and doc["steps"]==12,
            "Wrong synthetic binary or schedule")
    require(doc["summary"]==flow.analyze(doc),"Synthetic summary changed")
    return [flow.measurements(item,doc["steps"],n%2) for n,item in enumerate(doc["trials"])]


def check_models(docs,hashes,meta):
    first=None
    for job in JOBS[1:]:
        if job not in docs:
            continue
        doc=docs[job]
        require(doc["case"]==job,"Incorrect model job "+job)
        m=doc["meta"]
        audit.check_meta(m)
        require(m["cpus"]==[0,2,4] and m["sha256"]["server"]==meta["binaries"]["llama-server"]
                and m["sha256"]["checker"]==meta["binaries"]["check-desktop-logits"],
                "Worker or build identity")
        if first is None:
            first=m
        require(m==first,"Measurements used different hosts, weights or executables")
        if job in ("step","full"):
            audit.score_report(doc)
    if {"step","full"}<=docs.keys():
        audit.proofs(docs["step"],docs["full"])
    if "time" in docs:
        timing=docs["time"]
        require({"step","full"}<=docs.keys() and
                timing["proofs"]=={k:hashes[k] for k in ("step","full")},"Wrong prerequisite hashes")
        settings=timing["settings"]
        require((settings["prompt_n"],settings["steps"],settings["rounds"],settings["repeats"])==(32,32,4,2),
                "Wrong paired workload")
        audit.timing_report(timing,docs["step"],docs["full"])
    if "history" in docs:
        require("time" in docs and docs["history"]["timing"]==hashes["time"],"Wrong timing hash")
        audit.history_report(docs["history"],docs["time"],docs["step"],docs["full"])


def reports(paths,meta,originals=False,complete=False):
    require(set(paths)<=set(JOBS) and (not complete or set(paths)==set(JOBS)),"Incomplete study")
    records={}
    docs={}
    hashes={}
    for job in JOBS:
        if job not in paths:
            continue
        path=paths[job]
        raw=path.read_bytes()
        doc=docs[job]=audit.load(path)
        require(len(raw)>0 and path.name==NAMES[job],"Incorrect report path")
        hashes[job]=digest(raw)
        record=records[path.name]=dict(bytes=len(raw),sha256=hashes[job],case=job)
        if job=="flow":
            check_flow(doc,meta)
        else:
            data=journal.rebuild(doc,raw)
            if originals:
                require(data==path.with_name(path.name+".rows").read_bytes(),"Launch journal mismatch "+job)
            record["journal_sha256"]=digest(data)
    check_models(docs,hashes,meta)
    return records,docs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,help="Verify the unpatched source files")
    p.add_argument("--candidate",type=Path,help="Verify the patched source files")
    p.add_argument("--native",type=Path,help="Also check a fresh wrapped graph transcript")
    args=p.parse_args()
    meta=build(args.base,args.candidate)
    cases=native((HERE/"native.txt").read_text())
    if args.native:
        require(cases==native(args.native.read_text()),"New assembly and graph counts differ")
    print("Verified",meta["tree"],len(cases),"processes",sum(c["graphs"] for c in cases),
          "graphs",sum(c["values"] for c in cases),"FP32 values")


if __name__=="__main__":
    main()
