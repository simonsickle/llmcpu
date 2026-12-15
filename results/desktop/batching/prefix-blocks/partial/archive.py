"""Replay exact passing and rejected final-chunk experiments. No executable or weights needed."""
import argparse
import gzip
import json
from pathlib import Path
import re

import gate as g
from gate import HERE,eq,need,sha
import probe

SOURCE_FILES=("archive.py","gate.py","probe.py","test_probe.py","README.md")
PARENT="bece96b173f187a6be86de35d84ca788edcab5fb943736e5eceebe7dbea70630"
FIRST={"partial64-quick-granite-moe":"969ef1608bb9533b0a29b805c9aabfe2c13ee3e046328c3d66b1a44e87036be9",
       "partial64-quick-qwen3-0.6b":"0e66d96379ffbe837fdfe7d1009409145ab0823f6f21bef141daabebb3a675f5"}


def sources():
    parent=g.parse(g.read(g.STUDY/"window/rebuild/manifest.json",PARENT))
    eq(parent["binaries"],dict(avx512=g.SERVER,avx2=probe.AVX2),"Server inputs")
    return dict(source={name:sha((HERE/name).read_bytes()) for name in SOURCE_FILES},
                server_build=PARENT,prior=g.REFERENCE,configuration=g.CONTROL)


def identity(raw,log,packed):
    return dict(bytes=len(raw),sha256=sha(raw),log_sha256=sha(log),gzip_sha256=sha(packed))


def transcript(name,pin,doc):
    lines=[]
    for run in doc["runs"]:
        for case,row in zip(doc["cases"],run["rows"],strict=True):
            vals=(run["arm"],case["name"],len(case["ids"]),row["counts"]["cache_n"],
                  row["counts"]["prompt_n"],g.digest(row["answer"]["tokens"])[:12])
            lines.append(" ".join(map(str,vals)))
    result=doc["result"]
    lines.append(("PASS" if result["passed"] else "REJECT")+f" local-runs/mx18/{name}.json {pin} "+
                 json.dumps(result,sort_keys=True))
    return ("\n".join(lines)+"\n").encode()


def inspect(name,raw,log):
    doc=g.parse(raw)
    need(set(doc)=={"meta","runs","cases","result"},"Unexpected receipt")
    m=doc["meta"]
    binary=probe.AVX2 if m["avx2"] else g.SERVER
    result=g.compare(doc,binary)
    eq(result,doc["result"],"Changed reported result")
    need(log==transcript(name,sha(raw),doc),"Different console or verdict "+name)
    if name in FIRST:
        need(sha(raw)==FIRST[name],"Different first control")
    groups={}
    sampled=m["steps"]
    for i,(case,left,right) in enumerate(zip(doc["cases"],doc["runs"][0]["rows"],doc["runs"][1]["rows"],strict=True)):
        key=case["kind"]
        s=groups.setdefault(key,dict(inputs=0,rows=0,eligible=0,different=0,same_history=0,ids=0,texts=0))
        a,b=left["answer"],right["answer"]
        n=g.common(a["tokens"],b["tokens"])
        bad=[j for j,(x,y) in enumerate(zip(left["scores"],right["scores"],strict=True)) if x!=y]
        s["inputs"]+=1
        s["rows"]+=sampled
        s["eligible"]+=min(n+1,sampled)
        s["different"]+=len(bad)
        s["same_history"]+=sum(j<=n for j in bad)
        s["ids"]+=sum(x!=y for x,y in zip(a["tokens"],b["tokens"],strict=True))
        s["texts"]+=a["content"]!=b["content"]
    for k in ("seed","blocks"):
        if k in groups:
            need(not any(groups[k][f] for f in ("different","ids","texts")),"Unstable reference "+k)
    need(result["passed"]==all(not groups[k]["different"] and not groups[k]["ids"] and not groups[k]["texts"]
                               for k in groups if k!="diagnostic"),"Category outcome")
    return dict(model=m["model"],profile=m["profile"],isa="AVX2" if m["avx2"] else "AVX-512 VNNI",
                width=m["gguf"]["width"],verdict="Pass" if result["passed"] else "Reject",groups=groups)


def table(records):
    lines=["# Aligned partial-prefix controls","",
           "A score row covers the complete pre-sampling FP32 vocabulary. The same-history column counts changed rows "
           "among positions up to and including the first changed token of each request. The ID and text columns "
           "compare the complete streams, including any later differences after histories diverge.","",
           "| Model | ISA | Test | Outcome | Captures |","|---|---|---|---|---|"]
    for name,s in sorted(records.items()):
        group=set(s["groups"]) & {"scalar","tiled"}
        outcome=s["verdict"] if group else "Controls only"
        lines.append(f'| {s["model"]} | {s["isa"]} | {s["profile"]} | {outcome} | '
                     f'[JSON](raw/{name}.json.gz) · [Console](raw/{name}.log) |')
    for name,s in sorted(records.items()):
        lines.extend(["",f'## {s["model"]} · {s["isa"]} · {s["profile"]}',"",
                      f'Each score row hashes {s["width"]:,} FP32 values.',"",
                      "| Regime | Inputs | Changed rows | Changed on same history | Changed IDs | Changed texts |",
                      "|---|---:|---:|---:|---:|---:|"])
        for kind,label in (("seed","Uncached"),("blocks","Complete blocks"),("scalar","Below 64 queries"),
                           ("tiled","At least 64 queries"),("diagnostic","Outside proposed rule")):
            if kind in s["groups"]:
                g1=s["groups"][kind]
                lines.append(f'| {label} | {g1["inputs"]} | {g1["different"]}/{g1["rows"]} | '
                             f'{g1["same_history"]}/{g1["eligible"]} | {g1["ids"]}/{g1["rows"]} | '
                             f'{g1["texts"]}/{g1["inputs"]} |')
    return ("\n".join(lines)+"\n").encode()


def load(name,entry):
    blob=(HERE/"raw"/(name+".json.gz")).read_bytes()
    raw=gzip.decompress(blob)
    log=(HERE/"raw"/(name+".log")).read_bytes()
    eq(identity(raw,log,blob),entry["bytes"],"Changed JSON or console "+name)
    return raw,log


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",help="Check one original report stem")
    parser.add_argument("--extract",type=Path,help="Write exact expanded reports into a fresh folder")
    args=parser.parse_args()
    manifest=g.parse((HERE/"manifest.json").read_bytes())
    eq(manifest["inputs"],sources(),"Changed studies or driver sources")
    records=manifest["reports"]
    need(set(FIRST)<=set(records) and (not args.only or args.only in records),"Missing controls")
    need({p.name for p in (HERE/"raw").iterdir()}=={s+"."+ext for s in records for ext in ("json.gz","log")},
         "Missing or additional files")
    all_results={name:x["summary"] for name,x in records.items()}
    settings={(r["model"],r["isa"],r["profile"]) for r in all_results.values()}
    need(len(settings)==len(records),"Duplicate profile")
    need(table(all_results)==(HERE/"summary.md").read_bytes(),"Different table")
    expanded={}
    for name,row in sorted(records.items()):
        need(re.fullmatch("[A-Za-z0-9._-]+",name),"Unexpected report name")
        raw,log=load(name,row)
        if args.only and name!=args.only:
            continue
        summary=inspect(name,raw,log)
        eq(summary,row["summary"],"Changed row counts")
        print("VERIFIED",name,sha(raw),summary["verdict"])
        expanded[name]=raw
    if args.extract:
        args.extract.mkdir()
        for name,raw in expanded.items():
            with (args.extract/(name+".json")).open("xb") as stream:
                stream.write(raw)


if __name__=="__main__":
    main()
