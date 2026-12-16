"""Replay the Python overlay, real command traces and matched command clocks without a model."""
from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path
import re
from runpy import run_path
from types import SimpleNamespace

import evidence as e
from evidence import HERE,need,eq,read,parse,sha

RAW=HERE/"raw"
RECEIPTS=HERE/"receipts"
BASE="849d4288129763e3708c196f0349a4f71f297b32606050eeb9cee24e9f55be7f"
TREE="4b2ac3b2f55d84a7519c579f82955895519a6259ef989687c7bb22dc307e85fa"
RELEASE="e9e6d5310c97d1876b79fb47f36eccf0e9acced1eecb0c8d48f64aeba10c2f34"
FIRST="5556df7711451fdd3bb5baddaae3e587f3982d4a406958e57062addbf9694c72"
PATCHER="0ce049d8ca4f8f4a8be12a644eeacb57430b5da0279f9067d52c884687197f8f"


class Blob:
    def __init__(self,data):
        self.data=data

    def read_bytes(self):
        return self.data


def sources(repo=None):
    helper=e.COMMANDS.parent/"verify.py"
    read(helper,PATCHER)
    apply=run_path(str(helper))["apply"]
    before=parse(decompress((HERE/"preimage.json.gz").read_bytes()))
    eq({k:sha(v.encode()) for k,v in before.items()},e.PATCH["before"],"Script preimage")
    patch=decompress((HERE/"candidate.patch.gz").read_bytes())
    need(sha(patch)==e.PATCH["sha256"],"Changed CLI patch")
    first=decompress((RECEIPTS/"first.patch.gz").read_bytes())
    need(sha(first)==FIRST and patch==first.replace(
        b'getattr(args, "partial_prefix", False)',b'vars(args).get("partial_prefix", False)'),"Revision")
    read(RECEIPTS/"first-python.log","25acfc7cdc17c925f5a563f8b4b3b4d5254ec96ccddeb0971f8e613509b4f2d9")
    read(RECEIPTS/"python.log","50db25dd734ef1fb6627af8175ff01ef70d03e990e5b37389f10e3aa10c32265")
    need((RECEIPTS/"base").read_text().strip()==BASE and (RECEIPTS/"tree").read_text().strip()==TREE,
         "Wrong source tree")
    staged=decompress((RECEIPTS/"release.patch.gz").read_bytes())
    need(sha(staged)==RELEASE,"Staged patch")
    out={}
    pre,*parts=patch.split(b"diff --git ")
    need(not pre,"Patch prefix")
    for part,key in zip(parts,e.PATCH["after"],strict=True):
        source=before.get(key,"").encode()
        header,*hunks=re.split(rb"(?m)^@@ ",part)
        old=[f"--- a/{key}"] if source else ["new file mode 100644","--- /dev/null"]
        eq(header.decode().splitlines(),[f"a/{key} b/{key}",*old,f"+++ b/{key}"],"Hunk headers")
        out[key]=sha(apply(source,hunks))
    eq(out,e.PATCH["after"],"Script patch output")
    for part,key in zip(staged.split(b"diff --git ")[1:],e.PATCH["after"],strict=True):
        header,*hunks=re.split(rb"(?m)^@@ ",part)
        need(header.startswith(f"a/{key} b/{key}\n".encode()),"Staged paths")
        need(sha(apply(before.get(key,"").encode(),hunks))==out[key],"Staged file mismatch")
    if repo:
        for key,h in e.FILES.items():
            read(repo/key,h)
    return dict(base=BASE,tree=TREE,release=RELEASE,first=FIRST,overlay=e.SOURCE,patch=e.PATCH["sha256"],server=e.SERVER,helper=PATCHER,
                scripts={name:sha((HERE/name).read_bytes()) for name in ("commands.py","evidence.py","audit_cli.py")})


def identity(raw,log,packed):
    return dict(length=len(raw),sha256=sha(raw),gzip_sha256=sha(packed),console_sha256=sha(log))


def load(name,record):
    packed=(RAW/(name+".json.gz")).read_bytes()
    raw=decompress(packed)
    log=(RAW/(name+".log")).read_bytes()
    eq(record["bytes"],identity(raw,log,packed),"Changed report or console")
    return raw,log


def inspect(name,raw,log,records,native):
    doc=parse(raw)
    timed="protocol" in doc
    meta=doc["protocol"]["meta"] if timed else doc["meta"]
    profile=meta["score_source"]["profile"]
    need(profile in ("raw","chat","fields") and re.fullmatch("[A-Za-z0-9._-]+",name),"Invalid label")
    label=profile+("-avx2" if meta["score_source"]["avx2"] else "")
    score_blob=Blob(decompress((native/"raw"/f"qpartial66-{label}.json.gz").read_bytes()))
    scores,source=e.timing.protocol(score_blob,e.SERVER)
    pin=source["scores_sha256"]
    lines=[]
    if timed:
        target=doc["protocol"]["proof_sha256"]
        proof_name,=[k for k,v in records.items() if v["bytes"]["sha256"]==target]
        earlier,_=load(proof_name,records[proof_name])
        resident=Blob(decompress((native/"times"/f"qpartial66-time-{label}.json.gz").read_bytes()))
        args=SimpleNamespace(proof=Blob(earlier),scores=score_blob,resident_time=resident,server_sha=e.SERVER)
        gate=e.time_protocol(args,scores,pin)
        e.clocks(Blob(raw),scores,gate)
        for run in doc["launches"]:
            lines.append(f'{run["role"]} {run["elapsed_ns"]} {run["arrivals_ns"]} {run["stdout_sha256"]}')
    else:
        e.proof(Blob(raw),scores,pin)
        for run in doc["runs"]:
            credits=[r["counts"]["cache_n"] for r in run["rows"]]
            lines.append(f'{run["role"]} {sha(run["stdout"].encode())} {credits}')
    lines.append(f"PASS local-runs/mx18/{name}.json {sha(raw)} "+json.dumps(doc["result"],sort_keys=True))
    need(log==("\n".join(lines)+"\n").encode(),"Different console "+name)
    return dict(timed=timed,window=meta["window"],profile=label,scores_sha256=pin,result=doc["result"])


def table(records):
    lines=["# Qwen3 partial-prefix CLI checks","",
           "The serial schedule keeps the two directories grouped. Window runs interleave them on input, "
           "group work within eight rows and restore output order. The block and partial columns count "
           "evaluated prompt IDs. Exact answers compare the full visible response with the requested value.","",
           "| Task | Schedule | Blocks | Partial | Saved | Outputs | FP32 per arm | Exact | Console |",
           "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    timing=[]
    for label,record in sorted(records.items()):
        row=record["summary"]
        task=f'[{row["profile"]}](raw/{label}.json.gz)'
        schedule="Window" if row["window"] else "Serial"
        result=row["result"]
        if row["timed"]:
            s=result["wall"]
            timing.append(f'| {task} | {schedule} | {s["blocks_s"]:.3f} | {s["partial_s"]:.3f} | '
                          f'{s["ratio"]:.3f}× | {s["mad"]:.3f} | {s["wins"]}/4 | [Log](raw/{label}.log) |')
        else:
            a,b=(result["policies"][r]["evaluated"] for r in e.ROLES)
            lines.append(f'| {task} | {schedule} | {a:,} | {b:,} | {result["saved"]:,} | {result["outputs"]} | '
                         f'{result["fp32"]:,} | {result["exact"]}/8 | [Log](raw/{label}.log) |')
    if timing:
        lines.extend(["","## Complete process timings","",
                      "The columns show median seconds for each arm, median paired speedup and median absolute "
                      "deviation of those ratios. Each launch starts a new Python process and a new server.","",
                      "| Task | Schedule | Blocks | Partial | Speedup | MAD | Wins | Console |",
                      "|---|---|---:|---:|---:|---:|---:|---|",*timing])
    return ("\n".join(lines)+"\n").encode()


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--native",type=Path,default=e.QWEN)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--only")
    parser.add_argument("--extract",type=Path)
    args=parser.parse_args()
    manifest=parse((HERE/"manifest.json").read_bytes())
    eq(manifest["source"],sources(args.source),"CLI components")
    records=manifest["reports"]
    need(records and (not args.only or args.only in records),"Missing observations")
    need({x.name for x in RAW.iterdir()}=={n+ext for n in records for ext in (".json.gz",".log")},"Raw list")
    need(table(records)==(HERE/"summary.md").read_bytes(),"Changed table")
    if args.extract:
        args.extract.mkdir()
    for name,record in sorted(records.items()):
        raw,log=load(name,record)
        if args.only and name!=args.only:
            continue
        eq(inspect(name,raw,log,records,args.native),record["summary"],"Changed summary")
        print("VERIFIED",name,sha(raw))
        if args.extract:
            with (args.extract/(name+".json")).open("xb") as stream:
                stream.write(raw)


if __name__=="__main__":
    main()
