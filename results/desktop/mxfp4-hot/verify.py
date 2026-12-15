"""Verify CPU cache source fingerprints, graph checks and recorded model evidence."""
from collections import Counter
from pathlib import Path
import argparse
import json
import re

import audit
import flow
from audit import digest, require

HERE = Path(__file__).resolve().parent
BUILD = "3030234e6302b08afc962fb6c7ec1e001bed5f369126d59b930a0616d0fc7519"
# SHA-256 of canonical score evidence from the prior b13171 CPU reference in
# ../mxfp4-panel/raw/mxpanel51-{step,full}.json. Scope excludes elapsed times.
REFERENCE = {"step":"8e734fc91febdab4b0229718f5857e2c67bfc7709209c2f76518de0ff72c9bf2",
             "full":"22a5fd5702af20191bd25cf37fb101957210bf8ce3062a2b28956c20cc9383a4"}
FLOWS = {"best":[2], "drift":[0,1,2]}
CASES = ("best","step","full","drift","time","history")
BEST = "661fd88f57d40914205e5d4c857a4c1d9c483e24349eba20f4c01e9f354febe0"


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def check_sources(folder, expected):
    for name,h in expected.items():
        require(digest((folder/name).read_bytes()) == h, "Different "+name)


def native_log():
    # Preserve the entire historical transcript, including the compile and
    # symbol checks. The standalone graph runs start after the two fixtures.
    path = HERE/"native.log"
    return path.read_text().split("arms and a failed delivery.\n",1)[1].split(
        "local-runs/oss-runtime48/hot/check: OK",1)[0]


def build(base=None, candidate=None):
    record = HERE/"build.json"
    require(digest(record.read_bytes()) == BUILD, "Build fingerprint")
    b = audit.load(record)
    check_sources(HERE,b["captures"])
    check_sources(HERE,{"native.log":b["native_sha256"], "candidate.patch":b["patch_sha256"]})
    raw = (HERE/"candidate.patch").read_bytes()
    original, n = re.subn(b"(?m)^$(?=\\n)",b" ",raw)
    require(n==2 and digest(original)==b["raw_patch_sha256"],"Patch context")
    if base:
        check_sources(base,{**b["original"], **b["launchers"]})
        for k in b["candidate"].keys()-b["original"].keys():
            require(not (base/k).exists(),"Candidate file exists before patch")
    if candidate:
        check_sources(candidate,{**b["candidate"], **b["launchers"]})
    return b


def native(text):
    markers,groups = [],[]
    raw = audit.RAW
    vnni = "llmcpu MXFP4 AVX-VNNI"
    disabled = [[vnni,raw],["llmcpu MXFP4 stock"],[],[vnni]]+[[vnni,raw]]*4
    for line in text.splitlines():
        if line.startswith("llmcpu "):
            markers.append(line)
            continue
        i = len(groups)
        require(i < 10,"Too many processes")
        slots = max(2-i,0)
        stats = audit.counts(markers)
        if slots:
            need = [vnni,raw,audit.CONVERT,audit.REUSE,
                    f"llmcpu MXFP4 hot slots={slots} min=4 matrices=72 bytes={317260800*slots}"]
            require(stats[:3]==[37,4*slots+1,45*(4*slots+1)],"Observation or build count")
            # Four ordinary graph groups reuse 5 (two slots) or 2 (one slot)
            # matrices each. Three contenders attempt every strip. One builds
            # each strip, two see it busy or reuse it. A forced busy probe
            # precedes the race. Either interleaving is a valid outcome.
            reuse,busy = stats[3:]
            regular = 4*45*(5 if slots==2 else 2)
            require(1<=busy<=91 and reuse+busy==regular+91,"Contended ticket counts")
            graphs,values,absent = 44,953280,4
        else:
            need = disabled[i-2]
            require(not stats,"Unexpected cache on bypass")
            graphs,values,absent = 4,46080,0
        encoding = "llmcpu VNNI encoding AVX-512VL"
        require(markers.count(encoding)<=int(vnni in need) and
                Counter(s for s in markers if s!=encoding and not audit.STATS.fullmatch(s))==Counter(need),
                "Dispatch in native run "+str(i+1))
        require(line==f"PASS slots={slots} graphs={graphs} checked={values} inactive={absent}",
                "Missing coverage in native run "+str(i+1))
        groups.append(dict(slots=slots,graphs=graphs,values=values,counts=stats))
        markers=[]
    require(len(groups)==10 and not markers,"Missing native results")
    return groups


def synthetic(doc,case,b):
    require(doc["binary"]==b["binaries"]["flow"] and
            [doc["steps"],doc["rounds"],doc["modes"]]==[32,4,FLOWS[case]],"Traffic configuration")
    summary = flow.analyze(doc)
    require(canonical(doc["summary"])==canonical(summary),"Different graph summary")
    return summary


def model(docs,hashes,b):
    """The fixed launcher audits each arm separately. Here bind the historical runs together."""
    first = None
    for key in ("step","full","time","history"):
        if key not in docs:
            continue
        doc = docs[key]
        m = doc["meta"]
        audit.check_meta(m)
        require(doc["case"]==key and m["cpus"]==[0,2,4] and m["mask"]=="0x15","Model case or CPUs")
        binary = b["binaries"]
        require(m["sha256"]==dict(model=audit.GGUF,server=binary["llama-server"],
                checker=binary["check-desktop-logits"],reference=binary["upstream-check-desktop-logits"]),
                "Different executable")
        require(m["host"]==dict(cpu="AMD EPYC 9V74 80-Core Processor", memory_max="17179869184",
                cpu_max="400000 100000",page_bytes=4096),"Expected measured guest")
        if first is None:
            first = m
        require(canonical(m)==canonical(first),"Different metadata")
        if key in REFERENCE:
            row = audit.score_report(doc)
            data = {k:row[k] for k in ("prefix","inputs","winners","scores","rows")}
            require(digest(canonical(data))==REFERENCE[key],"b13171 reference changed")
        if key!="time":
            require(list(doc["runs"])==list(audit.EXACT),"Score launch order")
    if "step" in docs and "full" in docs:
        audit.proofs(docs["step"],docs["full"])
    if "time" in docs:
        t = docs["time"]
        require("step" in docs and "full" in docs and t["proofs"]=={k:hashes[k] for k in REFERENCE},
                "Missing or mismatched model proofs")
        require([t["settings"][k] for k in ("steps","prompt_n","repeats","rounds")]==[128,32,1,4],
                "Different service plan")
        audit.timing_report(t,docs["step"],docs["full"])
    if "history" in docs:
        require("time" in docs and docs["history"]["timing"]==hashes["time"],"Unbound history")
        audit.history_report(docs["history"],docs["time"],docs["step"],docs["full"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--native",type=Path)
    args=p.parse_args()
    build(args.base,args.candidate)
    runs=native(args.native.read_text() if args.native else native_log())
    print("Verified inputs,",len(runs),"native processes,",sum(x["graphs"] for x in runs),"graphs,",
          sum(x["values"] for x in runs),"FP32 comparisons")
