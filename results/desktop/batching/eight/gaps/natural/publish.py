"""Bind the original chat reports to their native receipt, score proof and exact console transcripts."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import re

import check as q
from check import HERE, c, equal, need, v
import archive as study
from archive import read
from report import report

PINS={"bench.py":"ed74fcc6a8a3d5d89ed3125819c470376b9ca09957c164a670dee3f2b6fd373d",
      "check.py":"510f03668b735596ef100035337d43b52c79d24f7559bd9b5b988c1c98cdcd28"}
FILES=(*PINS,"publish.py","test_natural.py","report.py","README.md")
RAW=HERE/"raw"


def label(key):
    need(type(key) is str and re.fullmatch(r"gapchat62-(q3|granite)-(scores|time[468])",key),"Invalid chat label")
    return key


def data(key):
    return tuple(gzip.decompress(read(RAW/(label(key)+suffix))) for suffix in (".json.gz",".log.gz"))


def logline(entry):
    m=entry["metrics"]
    eos=sum(row["stop"]=="eos" for row in entry["rows"])
    return (f'{entry.get("pair",0)} {entry["arm"]} prompts {m["prompt"]} outputs {m["tokens"]} '
            f'eos {eos} calls {m["calls"]} wall_ns {entry.get("wall_ns",0)}')


def record(key,body,log,native,load):
    doc=v.read(body)
    need(body==(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode(),"Noncanonical report")
    timing=doc["meta"]["format"]=="gapchat-time62-1"
    m=doc["meta"]["profile"] if timing else doc["meta"]
    equal([m["server_sha256"],m["source"]],[native["binary"],native["sources"]],"Mismatched gapsafe62 build")
    base="gapchat62-"+study.PREFIX[m["alias"]]
    entry=dict(alias=m["alias"],kind="time" if timing else "scores",sha256=c.sha(body),log_sha256=c.sha(log))
    if timing:
        proof_key=base+"-scores"
        pairs=doc["meta"]["pairs"]
        need(key==base+f"-time{pairs}","Wrong timing label")
        linked,_=load(proof_key)
        summary=q.check_timing(body,linked)
        entry.update(proof=proof_key,proof_sha256=c.sha(linked),pairs=pairs,stats=summary)
    else:
        need(key==base+"-scores","Wrong score label")
        entry["stats"]=q.proof(body)[-1]
    lines=[logline(e) for e in doc["launches"]]+[f"Verified {key}.json {c.sha(body)}"]
    need(log==("\n".join(lines)+"\n").encode(),"Console transcript drift")
    return entry


def coverage(index,complete):
    seen=set()
    for key,r in index.items():
        label(key)
        case=r["alias"],r["kind"]
        need(case not in seen,"Duplicate model result")
        seen.add(case)
        if r["kind"]=="time":
            need(index[r["proof"]]["sha256"]==r["proof_sha256"],"Timing linked to the wrong proof")
    if complete:
        need(seen=={(model,k) for model in c.MODELS for k in ("scores","time")},"Need both models and timings")


def products(index):
    docs={"captures.json":study.canonical(index),"summary.md":report(index)}
    need(RAW.is_dir() and not RAW.is_symlink(),"Missing raw archive")
    files={label(k)+s for k in index for s in (".json.gz",".log.gz")}
    need({p.name for p in RAW.iterdir()}==files,"Changed capture inventory")
    inputs={**docs,**{k:read(HERE/k) for k in FILES},**{"raw/"+k:read(RAW/k) for k in files}}
    docs["SHA256SUMS"]="".join(f"{c.sha(b)}  {k}\n" for k,b in sorted(inputs.items())).encode()
    return docs


def verify_products(index):
    for key,b in products(index).items():
        need(read(HERE/key)==b,"Changed "+key)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--native",type=Path,default=HERE.parent)
    p.add_argument("--complete",action="store_true")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--add",type=Path,nargs="+",help="Original reports with matching filenames and .log files")
    g.add_argument("--only",nargs="+",help="Recheck selected reports, including the proof for each timing")
    a=p.parse_args()
    for k,pin in {**study.TOOLS,**PINS}.items():
        need(c.sha(read((HERE if k in PINS else q.STUDY)/k))==pin,"Changed driver "+k)
    native=next(r for r in study.native(a.native).values() if r["tag"]=="gapsafe62")
    index={}
    if (HERE/"captures.json").exists():
        index=v.read(read(HERE/"captures.json"))
        verify_products(index)
    if a.add:
        incoming={}
        for p in a.add:
            k=label(p.stem)
            need(p.suffix==".json" and k not in incoming,"Duplicate or wrong input")
            streams=read(p),read(p.with_suffix(".log"))
            if k in index: need(data(k)==streams,"Conflicting capture")
            else: incoming[k]=streams
        load=lambda key:incoming[key] if key in incoming else data(key)
        index.update({key:record(key,*streams,native,load) for key,streams in incoming.items()})
        coverage(index,a.complete)
        RAW.mkdir(exist_ok=True)
        need(not RAW.is_symlink(),"Unexpected archive path")
        for key,streams in incoming.items():
            for suffix,raw in zip((".json.gz",".log.gz"),streams,strict=True):
                payload=gzip.compress(raw,compresslevel=4,mtime=0)
                need(gzip.decompress(payload)==raw,"Lossy import")
                with (RAW/(key+suffix)).open("xb") as f: f.write(payload)
        for name,blob in products(index).items():
            need(not (HERE/name).is_symlink(),name)
            (HERE/name).write_bytes(blob)
        verify_products(index)
    else:
        need(index,"Empty package")
        coverage(index,a.complete)
        for key in a.only or index:
            equal(record(key,*data(key),native,data),index[key],"Different result for "+key)
    print("Verified",len(index),"indexed captures",len(a.only or a.add or index),"selected")


if __name__=="__main__":
    main()
